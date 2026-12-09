"""Project workspace tool events onto the files of the current turn."""

from collections import Counter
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
_SEARCH_FLAGS = frozenset("inHFwlLvcqxsrR")
_SEARCH_COUNT_OPTIONS = {
    "--after-context",
    "--before-context",
    "--context",
    "--max-count",
}
_VALUE_OPTIONS = {
    "grep": {"-e", "--regexp"},
    "rg": {"-e", "--regexp", "-g", "--glob"},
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
}
_NO_MATCH = {"grep", "rg"}
_EDITS = {"create": "Created", "update": "Edited", "delete": "Deleted"}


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
    if search and command == "rg":
        named_options["--json"] = "json"
        named_options["--stats"] = "stats"
    iterator = iter(words)
    for word in iterator:
        if word == "--":
            operands.extend(iterator)
            break
        if word in values:
            value = next(iterator, None)
            if value is None:
                return None
            pattern |= word in {"-e", "--regexp"}
        elif word in named_options:
            options.add(named_options[word])
        elif word.startswith("-") and word != "-":
            parsed = _shell_flags(word, flags, iterator, search=search)
            if parsed is None:
                return None
            options.update(parsed)
        else:
            operands.append(word)
    if search and not pattern:
        return (operands[1:], options) if operands else None
    return operands, options


def _shell_flags(word, flags, iterator, *, search):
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
    if any(char in source for char in ("\n", "\r", "`", "$(", "${", "\\", "#")):
        return ()
    if match(r"\s*find(?:\s|$)", source):
        source = sub(r"\s+2>\s*/dev/null\s*$", "", source)
    try:
        lexer = shlex(source, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        lexer.commenters = ""
        words = list(lexer)
    except ValueError:
        return ()
    # shlex keeps quoted arguments together. Reject compound shell syntax and
    # leave expansion-dependent paths unattributed.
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


def _shell_targets(command, arguments, cwd, stdout):
    listing = command == "ls" or (command == "rg" and arguments[:1] == ["--files"])
    search = command in _NO_MATCH and not listing
    editing = command == "sed" and arguments[:1] == ["-i"]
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
    values = operands or (["."] if command in {"rg", "ls"} else [])
    paths = _literal_paths(values, cwd)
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


def _rg_json_path(line):
    try:
        record = msgspec.json.decode(line)
    except msgspec.DecodeError:
        return None
    if isinstance(record, dict) and record.get("type") == "match":
        data = record.get("data")
        path = data.get("path") if isinstance(data, dict) else None
        if isinstance(path, dict):
            return path.get("text")
    return None


def _sed_script(operands, *, editing):
    pattern = r"s/[^/]+/[^/]*/[gI]*" if editing else r"(?:[0-9]+(?:,[0-9]+|,\$)?)?p"
    return operands and fullmatch(pattern, operands.pop(0))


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
        self.latest_read = None
        self.shell_outcomes: Counter[str] = Counter()

    def snapshot(self, runs):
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
        self.latest_read = None
        self.shell_outcomes.clear()

    def observe(self, event):
        if event.type in {"run.start", "run.resume"} and event.run_id:
            if is_subagent(event.run_id, event.source_path, event.data):
                if (
                    event.data.get("root_run_id") or event.data.get("parent_run_id")
                ) in self.runs:
                    self.runs.add(event.run_id)
            elif event.type == "run.start" or self.root_run is None:
                self.start(event.run_id)
        if event.run_id not in self.runs:
            return
        if event.type in {"run.end", "run.error", "run.paused", "run.interrupted"}:
            self.pending = {
                key: value
                for key, value in self.pending.items()
                if key[0] != event.run_id
            }
        if event.type not in {"tool.start", "tool.end"}:
            return
        key = (
            event.run_id,
            event.source_path,
            event.data.get("tool_call_id") or event.data.get("tool_name"),
        )
        if event.type == "tool.start":
            if entries := self._started(event.data):
                self.pending[key] = entries
                self.latest = entries[-1][0]
            return
        self.pending.pop(key, None)
        self.record_completed(event)

    def record_completed(self, event):
        sources = agent_path(event.source_path)
        actor = sources[-1] if event.run_id != self.root_run and sources else None
        for path, action in dict.fromkeys(self._entries(event.data)):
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
            if (
                action == "Read"
                and event.data.get("tool_name") == "read"
                and isinstance(result := event.data.get("result"), str)
                and result
            ):
                self.latest_read = path, tuple(result[:8192].splitlines()[:12])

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
                for entry in _shell_entries(command, 0, self.cwd)
            )
            return entries or ((".", "Shell"),)
        return ()

    def record_lines(self, path, start, end):
        if type(start) is int and type(end) is int and 1 <= start <= end:
            ranges = self.line_ranges.setdefault(path, [])
            pair = (start, end)
            if pair not in ranges and len(ranges) < 128:
                ranges.append(pair)

    def _entries(self, data):
        if isinstance(change := data.get("workspace_change"), dict):
            if (path := _path(change.get("path"), self.cwd)) is not None:
                if action := _EDITS.get(change.get("operation")):
                    yield path, action
        if data.get("error") is not None:
            return
        name = data.get("tool_name")
        arguments = decode_arguments(data.get("arguments"))
        arguments = arguments if isinstance(arguments, dict) else {}
        result = data.get("result")
        if name in {"bash", "bash_tool"}:
            yield from self._shell(arguments.get("command"), result)
        elif name in {"read", "grep", "glob", "ls"}:
            yield from self._native(name, arguments, result)

    def _shell(self, command, result):
        try:
            command = decode_shell_command(command)
        except ValueError:
            return
        commands = command if isinstance(command, list) else [command]
        shell = parse_shell_result(result)
        if shell is None:
            return
        for source, output in zip(commands, shell.results):
            if output.status != "exited":
                self.shell_outcomes[output.status] += 1
                continue
            entries = _shell_entries(
                source, output.returncode, self.cwd, stdout=output.stdout
            )
            if entries:
                self.record_shell_lines(source, output.stdout, entries)
                yield from entries
            else:
                self.shell_outcomes[
                    "nonzero" if output.returncode else "unattributed"
                ] += 1

    def record_shell_lines(self, source, stdout, entries):
        if span := match(r"""\s*sed\s+-n\s+['"](\d+)(?:,(\d+))?p['"]\s""", source):
            start = int(span[1])
            for path, action in entries:
                if action == "Read":
                    self.record_lines(path, start, int(span[2] or span[1]))
        if match(r"\s*(?:rg|grep)\s", source) and match(
            r".*\s(?:-[A-Za-z]*n[A-Za-z]*|--line-number)(?:\s|$)", source
        ):
            paths = {path for path, action in entries if action == "Searched"}
            for line in stdout.splitlines():
                if part := match(r"(.+?):([1-9]\d*):", line):
                    path = _path(part[1], self.cwd, host_absolute_only=True)
                    if path in paths:
                        number = int(part[2])
                        self.record_lines(path, number, number)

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
            if name == "read" and type(limit := arguments.get("limit")) is int:
                start = arguments.get("offset") or 1
                if type(start) is int and limit > 0:
                    self.record_lines(path, start, start + limit - 1)
        if name in {"grep", "glob"} and isinstance(result, dict):
            matches = result.get("matches")
            if isinstance(matches, (list, tuple)):
                for match in islice(matches, _LIMIT):
                    if isinstance(match, dict):
                        if (path := _path(match.get("path"), self.cwd)) is not None:
                            yield path, "Searched"
                            line = match.get("line")
                            self.record_lines(path, line, line)
