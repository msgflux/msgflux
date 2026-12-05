"""Read the current local Git worktree without changing the index."""

import os
import subprocess
from pathlib import Path
from shutil import which

from msgflux.tui.activity import WorkspaceChange

_PATCH_FLAGS = (
    "--no-color",
    "--no-ext-diff",
    "--no-textconv",
    "--no-renames",
    "--src-prefix=a/",
    "--dst-prefix=b/",
    "--output-indicator-new=+",
    "--output-indicator-old=-",
    "--output-indicator-context= ",
    "--submodule=short",
)
_OPERATIONS = {b"A": "create", b"D": "delete"}


def _git(executable, cwd, *args):
    return subprocess.run(  # noqa: S603 - no shell or executable from the repository
        [
            executable,
            "--no-optional-locks",
            "-c",
            "core.fsmonitor=false",
            "-C",
            str(cwd),
            *args,
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=5,
        check=False,
    )


def _require_output(result):
    result.check_returncode()
    return result.stdout


def _change(path, operation, diff):
    return WorkspaceChange.from_data(
        {
            "path": os.fsdecode(path),
            "operation": operation,
            "diff": diff.decode(errors="replace"),
        }
    )


def _tracked_changes(data):
    if not data:
        return []
    raw, separator, patch = data.partition(b"\0\0")
    fields = raw.split(b"\0")
    blocks = patch.split(b"\ndiff --git ") if separator else []
    changes = []
    for index, (header, path) in enumerate(zip(fields[::2], fields[1::2])):
        diff = blocks[index] if index < len(blocks) else b""
        if index and diff:
            diff = b"diff --git " + diff
        operation = _OPERATIONS.get(header.rsplit(b" ", 1)[-1], "update")
        changes.append(_change(path, operation, diff))
    return changes


def read_workspace_diff(cwd):
    """Return current worktree changes, or None when Git does not apply."""
    git = which("git")
    if git is None:
        return None
    repository = _git(git, cwd, "rev-parse", "--show-toplevel")
    if repository.returncode:
        return None
    root = Path(os.fsdecode(repository.stdout.removesuffix(b"\n")))
    base = _git(git, root, "rev-parse", "--verify", "HEAD")
    if base.returncode:
        base = _git(git, root, "hash-object", "-t", "tree", "--stdin")
    tree = os.fsdecode(_require_output(base).strip())
    changes = _tracked_changes(
        _require_output(
            _git(git, root, "diff", "--raw", "-z", "--patch", *_PATCH_FLAGS, tree, "--")
        )
    )
    untracked = _require_output(
        _git(git, root, "ls-files", "--others", "--exclude-standard", "-z")
    )
    for path in filter(None, untracked.split(b"\0")):
        candidate = root / os.fsdecode(path)
        if not (candidate.is_symlink() or candidate.is_file()):
            continue
        patch = _git(
            git,
            root,
            "diff",
            "--no-index",
            *_PATCH_FLAGS,
            "--",
            os.devnull,
            "./" + os.fsdecode(path),
        )
        if patch.returncode not in (0, 1):
            if not candidate.exists() and not candidate.is_symlink():
                continue
            patch.check_returncode()
        changes.append(_change(path, "create", patch.stdout))
    return tuple(sorted(changes, key=lambda change: change.path))
