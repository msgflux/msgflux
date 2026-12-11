"""Project workspace tool events onto the files of the current turn."""

from __future__ import annotations

from collections import Counter, deque
from itertools import chain, islice
from pathlib import Path
from posixpath import normpath
from re import fullmatch, match, sub
from shlex import shlex

import msgspec

from msgflux.tools.shell import decode_shell_command
from msgflux.tui.builtin.tool_formatters import decode_arguments, parse_shell_result
from msgflux.tui.subagents import agent_path, is_subagent

_LIMIT = 500
_COMMAND_FLAGS = {
    "cat": "AbEnstTuv",
    "head": "qv",
    "tail": "qv",
    "sed": "nE",
    "ls": "aAhl1d",
    "wc": "clmwL",
    "stat": "fLt",
    "rm": "fivIrRd",
    "rmdir": "pv",
}
_SEARCH_FLAGS = frozenset("inHEFPGawIlLvcqxorRs")
_SEARCH_COUNT_OPTIONS = {
    "--after-context",
    "--before-context",
    "--context",
    "--max-count",
}
_VALUE_OPTIONS = {
    "grep": {"-e", "--regexp", "--include", "--exclude", "--exclude-dir"},
    "rg": {
        "-e",
        "--regexp",
        "-g",
        "--glob",
        "--iglob",
        "-t",
        "--type",
        "-T",
        "--type-not",
    },
    "head": {"-n", "--lines"},
    "tail": {"-n", "--lines"},
    "stat": {"-c", "--format", "--printf"},
}
_FIND_VALUE_OPTIONS = {
    "-name",
    "-iname",
    "-path",
    "-ipath",
    "-type",
    "-maxdepth",
    "-mindepth",
    "-newer",
}
_SEARCH_OPTIONS = {
    "--line-number": "n",
    "--files-with-matches": "l",
    "--files-without-match": "L",
    "--count": "c",
    "--with-filename": "H",
    "--no-filename": "h",
    "--extended-regexp": "",
    "--fixed-strings": "",
    "--perl-regexp": "",
    "--ignore-case": "",
    "--recursive": "r",
    "--dereference-recursive": "R",
    "--color=never": "",
    "--colour=never": "",
}
_RG_SEARCH_OPTIONS = {
    "--hidden",
    "--no-ignore",
    "--no-heading",
    "--heading",
    "--smart-case",
    "--case-sensitive",
    "--no-line-number",
    "--follow",
}
_NO_MATCH = {"grep", "rg"}
_EDITS = {"create": "Created", "update": "Edited", "delete": "Deleted"}
_EXPLORATION = {"Read", "Searched", "Listed", "Found", "Metadata"}
_EXPLORATION_COMMANDS = frozenset(
    {"cd", "rg", "grep", "find", "test", "[", "[[", *_COMMAND_FLAGS} - {"rm", "rmdir"}
)
_MUTATION_ACTIONS = {*_EDITS.values(), "Edit command", "Delete command"}
_PREVIEW_LIMIT = 12
_READ_PREVIEW_LINES = 5
_READ_PREVIEW_CHARS = 1024
_SUBCOMMANDS = {"cargo", "docker", "gh", "git", "go", "npm", "pip", "uv"}
_GIT_GLOBAL_VALUES = {
    "-C",
    "-c",
    "--config-env",
    "--git-dir",
    "--namespace",
    "--work-tree",
}
_GIT_GLOBAL_FLAGS = {
    "-p",
    "-P",
    "--no-pager",
    "--paginate",
    "--no-optional-locks",
    "--bare",
    "--no-replace-objects",
    "--literal-pathspecs",
}


class ExplorationPreview(msgspec.Struct, frozen=True):
    action: str
    path: str
    lines: tuple[str, ...]
    code: tuple[ExplorationCodeLine | None, ...] = ()
    operation: tuple | None = None


class ExplorationCodeLine(msgspec.Struct, frozen=True):
    path: str
    prefix: str = ""
    number: int | None = None


class SearchExcerpt(msgspec.Struct, frozen=True):
    text: str


def _path(value, cwd, *, host_absolute_only=False):
    if not isinstance(value, str) or not value or "\0" in value:
        return None
    if value.startswith("/"):
        if cwd:
            try:
                value = str(Path(value).relative_to(cwd))
            except ValueError:
                pass
        if value.startswith("/"):
            if host_absolute_only:
                return None
            value = value.lstrip("/")
    normalized = normpath(value or ".")
    if len(normalized) > 4096 or normalized.count("/") > 128:
        return None
    if normalized == ".." or normalized.startswith("../"):
        return None
    return normalized


def _shell_operands(words, command, *, search):
    operands = []
    options = set()
    pattern = False
    flags = _SEARCH_FLAGS if command in _NO_MATCH else _COMMAND_FLAGS[command]
    values = _VALUE_OPTIONS.get(command, ())
    named_options = dict(_SEARCH_OPTIONS) if search else {}
    if command == "rg":
        flags |= frozenset("SsuL")
        named_options["--json"] = "json"
        named_options["--stats"] = "stats"
        named_options.update(dict.fromkeys(_RG_SEARCH_OPTIONS, ""))
    iterator = iter(words)
    for word in iterator:
        if word == "--":
            operands.extend(iterator)
            break
        option, separator, attached = word.partition("=")
        if option in values:
            value = attached if separator else next(iterator, None)
            if value is None:
                return None
            pattern |= option in {"-e", "--regexp"}
        elif word in named_options:
            options.add(named_options[word])
        elif word.startswith("-") and word != "-":
            parsed = _shell_flags(word, flags, iterator, command=command, search=search)
            if parsed is None:
                return None
            options.update(parsed)
        else:
            operands.append(word)
    if search and not pattern:
        return (operands[1:], options) if operands else None
    return operands, options


def _shell_flags(word, flags, iterator, *, command, search):
    if command in {"head", "tail"} and fullmatch(r"-[0-9]+", word):
        return ""
    short_flags = word[1:]
    if search and (count := _search_count_option(word)):
        short_flags, value = count
        if value is None:
            value = next(iterator, None)
        if value is None or not fullmatch(r"[0-9]+", value):
            return None
    return short_flags if all(char in flags for char in short_flags) else None


def _search_count_option(word):
    name, separator, value = word.partition("=")
    if name in _SEARCH_COUNT_OPTIONS:
        return "", value if separator else None
    if short := fullmatch(r"-([A-Za-z]*)[ABCm]([0-9]*)", name):
        if separator and short[2]:
            return None
        return short[1], value if separator else short[2] or None
    return None


def _shell_entries(source, returncode, cwd, *, stdout=""):
    if (
        not isinstance(source, str)
        or len(source) > 8192
        or not isinstance(returncode, int)
    ):
        return ()
    if not _literal_shell_source(source):
        return ()
    source = sub(r"\s+2>\s*/dev/null\s*$", "", source)
    try:
        lexer = shlex(source, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        lexer.commenters = ""
        words = list(lexer)
    except ValueError:
        return ()
    if words[:2] == ["git", "grep"]:
        words = ["grep", "-r", *words[2:]]
    # shlex keeps quoted arguments together. Reject compound shell syntax and
    # leave expansion-dependent paths unattributed.
    if stdout and returncode == 0:
        words = _limited_pipeline(words)
    if not words or any(word and all(c in "();<>|&" for c in word) for word in words):
        return ()
    command = words[0]
    if command == "find" and returncode == 0:
        return _find_entries(words[1:], cwd, stdout)
    if command not in _COMMAND_FLAGS and command not in _NO_MATCH:
        return ()
    if returncode and not (command in _NO_MATCH and returncode == 1):
        return ()
    return _shell_targets(command, words[1:], cwd, stdout if returncode == 0 else "")


def _literal_shell_source(source):
    if any(char in source for char in ("\n", "\r", "`", "$(", "${")):
        return False
    unquoted = sub(r"'[^']*'|\"(?:\\.|[^\"\\])*\"", "", source)
    return "\\" not in unquoted and "#" not in unquoted


def _limited_pipeline(words):
    if "|" not in words:
        return words
    index = words.index("|")
    tail = words[index + 1 :]
    if (
        len(tail) == 3
        and tail[:2] == ["sed", "-n"]
        and _sed_script(tail[2:], editing=False)
        and words[0] in {"rg", "grep", "find", "ls", "cat", "sed", "head", "tail"}
    ):
        return words[:index]
    if not tail or tail[0] not in {"head", "tail"}:
        return words
    args = tail[1:]
    if not (
        not args
        or (len(args) == 1 and fullmatch(r"-[0-9]+", args[0]))
        or (len(args) == 2 and args[0] == "-n" and args[1].isdecimal())
    ):
        return words
    if words[0] in {"rg", "grep", "find", "ls", "cat", "sed", "head", "tail"}:
        return words[:index]
    return words


def _shell_context(source, cwd):
    if not cwd or not isinstance(source, str):
        return source, cwd, "."
    prefix = match(
        r"""\s*cd\s+(?:--\s+)?('([^']+)'|"([^"]+)"|([^\s;&|]+))\s*&&\s*""",
        source,
    )
    if not prefix:
        return source, cwd, "."
    target = next(value for value in prefix.groups()[1:] if value is not None)
    if any(char in target for char in "$`~*?[\\"):
        return source, cwd, "."
    root = Path(cwd)
    destination = Path(normpath(str(root / target)))
    if not destination.is_relative_to(root):
        return source, cwd, "."
    return source[prefix.end() :], str(destination), str(destination.relative_to(root))


def _project_shell_entries(entries, prefix):
    return tuple((normpath(f"{prefix}/{path}"), action) for path, action in entries)


def _shell_targets(command, arguments, cwd, stdout):
    listing = command == "ls" or (command == "rg" and arguments[:1] == ["--files"])
    search = command in _NO_MATCH and not listing
    editing = command == "sed" and bool(arguments) and _sed_in_place(arguments[0])
    parsed = _shell_operands(
        arguments[1:] if (command == "rg" and listing) or editing else arguments,
        command,
        search=search,
    )
    if parsed is None:
        return ()
    operands, options = parsed
    if command == "sed" and not _sed_script(operands, editing=editing):
        return ()
    action = "Listed" if listing else ("Searched" if search else "Read")
    if editing:
        action = "Edit command"
    elif command == "stat":
        action = "Metadata"
    elif command in {"rm", "rmdir"}:
        action = "Delete command"
    implicit_root = command in {"rg", "ls"} or (search and options & {"r", "R"})
    values = operands or (["."] if implicit_root else [])
    paths = _literal_paths(values, cwd)
    if listing and command == "rg":
        listed = _paths_in_scope(stdout.splitlines(), paths, cwd)
        return (
            *((path, action) for path in paths),
            *((path, "Found") for path in listed if path not in paths),
        )
    matches = _search_matches(command, stdout, options, paths, cwd) if search else ()
    return (
        *((path, action) for path in paths),
        *((path, "Searched") for path in matches),
    )


def _literal_paths(values, cwd):
    return tuple(
        path
        for value in values
        if value != "-" and not any(char in value for char in "$*?[~{}#")
        if (path := _path(value, cwd, host_absolute_only=True)) is not None
    )


def _find_entries(arguments, cwd, stdout):
    roots = []
    predicates = iter(arguments)
    for word in predicates:
        if word.startswith("-") or word == "!":
            predicates = chain((word,), predicates)
            break
        roots.append(word)
    separator = "\n"
    for option in predicates:
        if option in _FIND_VALUE_OPTIONS:
            if next(predicates, None) is None:
                return ()
        elif option == "-print0":
            separator = "\0"
        elif option != "-print":
            return ()
    paths = _literal_paths(roots or ["."], cwd)
    found = _paths_in_scope(stdout.split(separator) if stdout else (), paths, cwd)
    return (
        *((path, "Listed") for path in paths),
        *((path, "Found") for path in found if path not in paths),
    )


def _search_matches(command, stdout, options, roots, cwd):
    if not stdout or not roots or options & {"L", "q", "h"}:
        return ()
    if "json" in options:
        candidates = (_rg_json_path(line) for line in stdout.splitlines())
    elif "heading" in options:
        candidates = (path for path, _ in _search_headings(stdout))
    elif "l" in options:
        candidates = iter(stdout.splitlines())
    elif "c" in options:
        candidates = (
            parsed[1]
            for line in stdout.splitlines()
            if (parsed := fullmatch(r"(.+):[1-9]\d*", line))
        )
    elif "n" in options:
        candidates = (
            parsed[1]
            for line in stdout.splitlines()
            if (parsed := match(r"(.+?):[1-9]\d*:", line))
        )
    elif command == "rg" or options & {"H", "r", "R"}:
        candidates = (
            path
            for line in stdout.splitlines()
            if (path := line.partition(":")[0]) != line
        )
    else:
        return ()
    return _paths_in_scope(candidates, roots, cwd)


def _paths_in_scope(candidates, roots, cwd):
    paths = {}
    for value in candidates:
        path = _path(value, cwd, host_absolute_only=True)
        if path is not None and any(
            root in {".", path} or path.startswith(f"{root}/") for root in roots
        ):
            paths[path] = None
            if len(paths) >= _LIMIT:
                break
    return tuple(paths)


def _rg_json_match(line):
    try:
        record = msgspec.json.decode(line)
    except msgspec.DecodeError:
        return None, None
    if isinstance(record, dict) and record.get("type") == "match":
        data = record.get("data")
        if isinstance(data, dict) and isinstance(path := data.get("path"), dict):
            return path.get("text"), data.get("line_number")
    return None, None


def _rg_json_path(line):
    return _rg_json_match(line)[0]


def _search_headings(stdout):
    path = None
    for line in stdout.splitlines():
        if part := match(r"^([1-9]\d{0,9}):", line):
            if path:
                yield path, int(part[1])
        elif not match(r"^[1-9]\d{0,9}-", line):
            path = line


def _sed_script(operands, *, editing):
    pattern = r"s/[^/]+/[^/]*/[gI]*" if editing else r"(?:[0-9]+(?:,[0-9]+|,\$)?)?p"
    return operands and fullmatch(pattern, operands.pop(0))


def _shell_commands(command):
    try:
        decoded = decode_shell_command(command)
    except ValueError:
        return ()
    if isinstance(decoded, str):
        return (decoded,)
    if isinstance(decoded, list):
        return tuple(item for item in decoded if isinstance(item, str))
    return ()


def _execution_names(source, *, include_exploration=False):
    # A here-document body is data. Only identify programs on its opening line.
    if "<<" in source.partition("\n")[0]:
        source = source.partition("\n")[0]
    lexer = shlex(source[:8192], posix=True, punctuation_chars=";&|<>\n")
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    try:
        words = list(lexer)
    except ValueError:
        return ()
    names = []
    command = []
    for part in words:
        if part and all(char in ";&|\n" for char in part):
            if name := _execution_name(
                command, include_exploration=include_exploration
            ):
                names.append(name)
            command.clear()
        elif command or not fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*=.*", part):
            command.append(part)
    if name := _execution_name(command, include_exploration=include_exploration):
        names.append(name)
    return tuple(names)


def _execution_name(command, *, include_exploration):
    if not command:
        return None
    name = Path(command[0]).name
    if not fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.+-]*", name):
        return None
    if include_exploration or name not in _EXPLORATION_COMMANDS:
        return _with_subcommand(name, command[1:])
    args = command[1 : command.index("--")] if "--" in command else command[1:]
    if name == "sed" and any(_sed_in_place(arg) for arg in args):
        return name
    if name == "find" and set(args) & {"-delete", "-exec", "-execdir", "-ok", "-okdir"}:
        return name
    if any(arg.startswith(">") for arg in args):
        return name
    return None


def _with_subcommand(name, arguments):
    if name not in _SUBCOMMANDS:
        return name
    words = iter(arguments)
    for word in words:
        if name == "git":
            if word in _GIT_GLOBAL_VALUES:
                next(words, None)
                continue
            if word in _GIT_GLOBAL_FLAGS or (
                "=" in word and word.partition("=")[0] in _GIT_GLOBAL_VALUES
            ):
                continue
        return f"{name} {word}" if fullmatch(r"[a-z][a-z0-9-]{0,31}", word) else name
    return name


def _sed_in_place(option):
    return (
        option == "--in-place"
        or option.startswith("--in-place=")
        or bool(fullmatch(r"-[nErzu]*i.*", option))
    )


def _preview_search_lines(lines, entries, cwd, prefix):
    paths = {path for path, action in entries if action == "Searched"}
    only_path = next(iter(paths)) if len(paths) == 1 else None
    for line in lines:
        if found := match(r"^(.+?)([:\-])([1-9]\d{0,9})\2", line):
            path = _path(found[1], cwd, host_absolute_only=True)
            if (
                path is not None
                and (projected := normpath(f"{prefix}/{path}")) in paths
            ):
                yield ExplorationCodeLine(projected, found[0], int(found[3]))
                continue
        if only_path and (number := match(r"^([1-9]\d{0,9})[:\-]", line)):
            yield ExplorationCodeLine(only_path, number[0], int(number[1]))
        else:
            yield None


def _native_grep_preview(result, cwd):
    matches = result.get("matches")
    if not isinstance(matches, (tuple, list)):
        return ""
    lines = []
    for item in islice(matches, _PREVIEW_LIMIT + 1):
        if not isinstance(item, dict):
            continue
        path = _path(item.get("path"), cwd)
        number, content = item.get("line"), item.get("text")
        if path is not None and type(number) is int and isinstance(content, str):
            lines.append(f"{path}:{number}:{content[:8192]}")
    return "\n".join(lines) or "No matches"


def _shell_read_span(source, stdout):
    count = len(stdout.splitlines())
    if not count or "|" in source:
        return None
    if span := match(r"""\s*sed\s+-n\s+['"]?(\d+)(?:,(\d+))?p['"]?\s""", source):
        first = int(span[1])
        return first, min(int(span[2] or span[1]), first + count - 1)
    if match(r"\s*(?:cat|head)\s", source):
        return 1, count
    if match(r"\s*tail\s", source):
        start = match(r"\s*tail\s+(?:-n\s+|--lines[=\s]+)\+([1-9]\d{0,9})\s", source)
        if start:
            first = int(start[1])
            return first, first + count - 1
        return -count, -1
    return None


def _shell_search_positions(source, stdout, entries, cwd, prefix):
    paths = {path for path, action in entries if action == "Searched"}
    if match(r".*\s--json(?:\s|$)", source):
        positions = (_rg_json_match(line) for line in stdout.splitlines())
    elif match(r".*\s--heading(?:\s|$)", source):
        positions = _search_headings(stdout)
    elif match(r".*\s(?:-[A-Za-z]*n[A-Za-z]*|--line-number)(?:\s|$)", source):
        for line in _preview_search_lines(stdout.splitlines(), entries, cwd, prefix):
            if line is not None and line.prefix.endswith(":"):
                yield line.path, line.number
        return
    else:
        yield from _search_excerpts(source, stdout, paths, cwd, prefix)
        return
    for path, number in positions:
        relative = _path(path, cwd, host_absolute_only=True)
        if (
            relative is not None
            and (projected := normpath(f"{prefix}/{relative}")) in paths
        ):
            yield projected, number


def _search_excerpts(source, stdout, paths, cwd, prefix):
    if match(
        r".*\s(?:-[A-Za-z]*[clLoqABC][A-Za-z0-9]*|--count|--files-with[^\s]*|--only-matching|--quiet|--(?:after-|before-)?context(?:=\d+)?)(?:\s|$)",
        source,
    ):
        return
    for line in stdout.splitlines():
        candidate, separator, text = line.partition(":")
        relative = _path(candidate, cwd, host_absolute_only=True) if separator else None
        projected = normpath(f"{prefix}/{relative}") if relative is not None else None
        if projected in paths and text.strip():
            yield projected, SearchExcerpt(text[:4096])
        elif len(paths) == 1 and line.strip():
            yield next(iter(paths)), SearchExcerpt(line[:4096])


class WorkspaceActivity:
    def __init__(self, cwd):
        self.cwd = cwd
        self.root_run = None
        self.runs = set()
        self.paths = {}
        self.actors = {}
        self.line_ranges = {}
        self.pending = {}
        self.latest = None
        self.latest_mutation = None
        self.previews = deque(maxlen=2)
        self.file_operations = deque(maxlen=120)
        self.shell_outcomes: Counter[str] = Counter()
        self.exploration_outcomes: Counter[str] = Counter()
        self.shell_running = {}
        self.execution_finished = {}

    def snapshot(self, runs, running_tools=()):
        for run in runs:
            run_id = run.get("run_id")
            if run_id and not is_subagent(run_id, run.get("source_path", ()), run):
                self.start(run_id)
        self.runs.update(
            run["run_id"]
            for run in runs
            if self.root_run
            and run.get("run_id")
            and run.get("root_run_id") == self.root_run
        )
        self.shell_running.clear()
        for tool in running_tools:
            if tool.get("tool_name") in {"bash", "bash_tool"}:
                key = (
                    tool.get("run_id"),
                    tuple(tool.get("source_path", ())),
                    tool.get("tool_call_id") or tool.get("tool_name"),
                )
                self.shell_running[key] = self.shell_names(tool.get("arguments")) or (
                    "bash",
                )

    def start(self, run_id):
        if run_id == self.root_run:
            return
        self.root_run = run_id
        self.runs = {run_id}
        self.paths.clear()
        self.actors.clear()
        self.line_ranges.clear()
        self.pending.clear()
        self.latest = None
        self.latest_mutation = None
        self.previews.clear()
        self.file_operations.clear()
        self.shell_outcomes.clear()
        self.exploration_outcomes.clear()
        self.shell_running.clear()

    def observe(self, event, *, card=None):
        if event.type in {"run.start", "run.resume"} and event.run_id:
            self.observe_run(event)
        if event.run_id not in self.runs:
            return
        if event.type in {"run.end", "run.error", "run.paused", "run.interrupted"}:
            self.pending = {
                key: value
                for key, value in self.pending.items()
                if key[0] != event.run_id
            }
            self.shell_running = {
                key: names
                for key, names in self.shell_running.items()
                if key[0] != event.run_id
            }
        if event.type not in {"tool.start", "tool.end"}:
            return
        key = (
            event.run_id,
            event.source_path,
            event.data.get("tool_call_id")
            or event.data.get("tool_name")
            or event.data.get("name"),
        )
        if event.data.get("tool_name") in {"bash", "bash_tool"}:
            self.observe_shell(event, key, card)
        elif event.type == "tool.end" and card is not None and card.status != "Running":
            self.remember_execution(key, card, (card.name,))
        if event.type == "tool.start":
            if entries := self._started(event.data):
                self.pending[key] = entries
                self.latest = entries[-1][0]
            return
        self.pending.pop(key, None)
        self.record_completed(event, key, card=card)

    def observe_run(self, event):
        if is_subagent(event.run_id, event.source_path, event.data):
            if (
                event.data.get("root_run_id") or event.data.get("parent_run_id")
            ) in self.runs:
                self.runs.add(event.run_id)
        elif event.type == "run.start" or self.root_run is None:
            self.start(event.run_id)

    @staticmethod
    def shell_names(arguments):
        args = decode_arguments(arguments, max_length=None)
        commands = (
            _shell_commands(args.get("command")) if isinstance(args, dict) else ()
        )
        return tuple(
            dict.fromkeys(
                name
                for cmd in commands
                for name in _execution_names(cmd, include_exploration=True)
            )
        )

    def observe_shell(self, event, key, card):
        if event.type == "tool.start":
            self.shell_running[key] = self.shell_names(event.data.get("arguments")) or (
                "bash",
            )
            return
        names = self.shell_running.pop(key, None)
        if card is not None and card.status != "Running":
            names = self.shell_names(card.inspection_arguments) or names
            self.remember_execution(key, card, names or (card.name,))

    def remember_execution(self, key, card, labels):
        self.execution_finished.pop(key, None)
        self.execution_finished[key] = (card, labels)

    def record_completed(self, event, key=None, *, card=None):
        sources = agent_path(event.source_path)
        actor = sources[-1] if event.run_id != self.root_run and sources else None
        data = event.data
        if card is not None and (
            data.get("arguments") is None or data.get("tool_name") is None
        ):
            data = {
                **data,
                "arguments": card.inspection_arguments,
                "tool_name": card.tool_name,
            }
        entries = dict.fromkeys(self._entries(data, key))
        if entries and key is not None:
            self.file_operations.append((key, entries))
        for path, action in entries:
            if path not in self.paths and len(self.paths) >= _LIMIT:
                oldest = next(iter(self.paths))
                self.paths.pop(oldest)
                self.actors.pop(oldest, None)
                self.line_ranges.pop(oldest, None)
            actions = self.paths.pop(path, Counter())
            actions[action] += 1
            self.paths[path] = actions
            if actor:
                actors = self.actors.setdefault(path, [])
                if actor not in actors and len(actors) < 8:
                    actors.append(actor)
            self.latest = path
            if action in _MUTATION_ACTIONS:
                self.latest_mutation = (action, path)

    def operations_for(self, path):
        for key, entries in reversed(self.file_operations):
            for candidate, action in entries:
                if candidate == path:
                    yield key, action
                    break

    def remember_exploration(
        self, entries, output, *, source=None, cwd=None, prefix=".", operation=None
    ):
        target = next(
            ((path, action) for path, action in entries if action in _EXPLORATION),
            None,
        )
        if target is None:
            return
        path, action = target
        line_limit = _READ_PREVIEW_LINES if action == "Read" else _PREVIEW_LIMIT
        char_limit = _READ_PREVIEW_CHARS if action == "Read" else 8192
        sample = output[:char_limit].splitlines()
        lines = tuple(sample[:line_limit])
        code = ()
        if source == "read" and action == "Read" and len(entries) == 1:
            code = (ExplorationCodeLine(path),) * len(lines)
        elif action == "Searched":
            code = tuple(_preview_search_lines(lines, entries, cwd, prefix))
        if len(sample) > line_limit or len(output) > char_limit:
            lines = (*lines, "…")
        self.previews.append(ExplorationPreview(action, path, lines, code, operation))

    def _started(self, data):
        name = data.get("tool_name")
        args = decode_arguments(data.get("arguments"))
        if not isinstance(args, dict):
            return ()
        actions = {
            "read": "Read",
            "grep": "Searched",
            "glob": "Searched",
            "ls": "Listed",
            "write": "Edited",
            "edit": "Edited",
            "apply_patch": "Edited",
            "delete": "Deleted",
        }
        if (
            name in actions
            and (path := _path(args.get("path", "."), self.cwd)) is not None
        ):
            action = (
                _EDITS.get(args.get("operation"), "Edited")
                if name == "apply_patch"
                else actions[name]
            )
            return ((path, action),)
        if name in {"bash", "bash_tool"}:
            try:
                commands = decode_shell_command(args.get("command"))
            except ValueError:
                return ()
            commands = commands if isinstance(commands, list) else [commands]
            entries = tuple(
                entry
                for command in islice(commands, 16)
                for entry in self._shell_paths(command, 0)
            )
            return entries or ((".", "Shell"),)
        return ()

    def record_lines(self, path, start, end, *, action="Read"):
        if (
            type(start) is int
            and type(end) is int
            and (1 <= start <= end or start <= end < 0)
        ):
            self.record_line_activity(path, (start, end, action))

    def record_line_activity(self, path, span):
        ranges = self.line_ranges.setdefault(path, [])
        if span not in ranges and len(ranges) < 128:
            ranges.append(span)

    def _entries(self, data, operation=None):
        if isinstance(change := data.get("workspace_change"), dict):
            if (path := _path(change.get("path"), self.cwd)) is not None:
                if action := _EDITS.get(change.get("operation")):
                    yield path, action
        if data.get("error") is not None:
            return
        name = data.get("tool_name")
        arguments = decode_arguments(data.get("arguments"), max_length=None)
        arguments = arguments if isinstance(arguments, dict) else {}
        result = data.get("result")
        if name in {"bash", "bash_tool"}:
            yield from self._shell(arguments.get("command"), result, operation)
        elif name in {"read", "grep", "glob", "ls"}:
            entries = tuple(self._native(name, arguments, result))
            if isinstance(result, str):
                preview = result
            elif name == "grep" and isinstance(result, dict):
                preview = _native_grep_preview(result, self.cwd)
            else:
                preview = "\n".join(path for path, _ in dict.fromkeys(entries[1:12]))
            self.remember_exploration(
                entries, preview, source=name, cwd=self.cwd, operation=operation
            )
            yield from entries

    def _shell(self, command, result, operation=None):
        commands = _shell_commands(command)
        if not commands:
            return
        shell = parse_shell_result(result)
        if shell is None:
            self.count_shell_outcome("unattributed", ", ".join(commands))
            return
        for command_text, output in zip(commands, shell.results):
            if output.status != "exited":
                self.count_shell_outcome(output.status, command_text)
                continue
            source, cwd, prefix = _shell_context(command_text, self.cwd)
            entries = _shell_entries(
                source, output.returncode, cwd, stdout=output.stdout
            )
            if entries:
                stdout = output.stdout
                if output.returncode == 1 and entries[0][1] == "Searched":
                    stdout = "No matches"
                elif entries[0][1] == "Listed" and "\0" in stdout:
                    stdout = stdout[:8192].replace("\0", "\n")
                projected = _project_shell_entries(entries, prefix)
                reader = match(r"\s*(?:cat|head|tail|sed)\s", source)
                self.remember_exploration(
                    projected,
                    stdout,
                    source="read" if reader else None,
                    cwd=cwd,
                    prefix=prefix,
                    operation=operation,
                )
                if output.returncode == 0:
                    self.record_shell_lines(
                        source, output.stdout, projected, cwd, prefix
                    )
                yield from projected
            else:
                self.count_shell_outcome(
                    "nonzero" if output.returncode else "unattributed", command_text
                )

    def count_shell_outcome(self, status, source):
        self.shell_outcomes[status] += 1
        if not _execution_names(source):
            self.exploration_outcomes[status] += 1

    def _shell_paths(self, source, returncode):
        source, cwd, prefix = _shell_context(source, self.cwd)
        return _project_shell_entries(_shell_entries(source, returncode, cwd), prefix)

    def record_shell_lines(self, source, stdout, entries, cwd, prefix):
        reads = tuple(path for path, action in entries if action == "Read")
        if len(reads) == 1 and (span := _shell_read_span(source, stdout)):
            self.record_lines(reads[0], *span)
        if any(action == "Searched" for _, action in entries):
            for path, position in _shell_search_positions(
                source, stdout, entries, cwd, prefix
            ):
                if isinstance(position, SearchExcerpt):
                    self.record_line_activity(path, position)
                else:
                    self.record_lines(path, position, position, action="Searched")

    def _native(self, name, arguments, result):
        action = {
            "read": "Read",
            "grep": "Searched",
            "glob": "Searched",
            "ls": "Listed",
        }[name]
        value = result.get("path") if isinstance(result, dict) else None
        if (path := _path(value or arguments.get("path", "."), self.cwd)) is not None:
            yield path, action
            if name == "read":
                limit = arguments.get("limit")
                start = arguments.get("offset") or 1
                if isinstance(result, str):
                    count = len(result.splitlines())
                    limit = min(limit, count) if type(limit) is int else count
                if type(start) is int and type(limit) is int and limit > 0:
                    self.record_lines(path, start, start + limit - 1)
        if name in {"grep", "glob"} and isinstance(result, dict):
            matches = result.get("matches")
            if isinstance(matches, (list, tuple)):
                for match in islice(matches, _LIMIT):
                    if isinstance(match, dict):
                        if (path := _path(match.get("path"), self.cwd)) is not None:
                            yield path, "Searched"
                            line = match.get("line")
                            self.record_lines(path, line, line, action="Searched")
