"""Native Git worktree inventory and admission for the service host."""

import os
import subprocess
from contextlib import suppress
from hashlib import sha256
from pathlib import Path
from shutil import disk_usage, which
from typing import Annotated

import msgspec

from msgflux.runtime.service.records import (
    ServiceBusyError,
    ServiceConflictError,
    ServiceWorktree,
)


class GitWorktreeConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    directory: str | None = None
    max_per_repo: Annotated[int, msgspec.Meta(ge=1)] = 2000
    min_free_bytes: Annotated[int, msgspec.Meta(ge=0)] = 2 * 1024**3


def worktree_directory_name(branch: str, directory: str | None) -> str:
    name = branch.replace("/", "-") if directory is None else directory
    if name in {"", ".", ".."} or Path(name).name != name:
        raise ValueError("The worktree directory name must be a single path component.")
    if any(character.isspace() for character in name):
        raise ValueError("The worktree directory name must not contain whitespace.")
    return name


def _git(cwd: Path, *arguments: str) -> bytes:
    git = which("git")
    if git is None:
        raise ValueError("Git is unavailable on the Agent Service host.")
    try:
        result = subprocess.run(  # noqa: S603 - native Git arguments without a shell
            [git, "-C", str(cwd), *arguments],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            timeout=120,
        )
    except FileNotFoundError as error:
        raise ValueError("Git is unavailable on the Agent Service host.") from error
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError(f"Git could not complete the operation: {error}") from error
    if result.returncode:
        detail = result.stderr.decode(errors="replace").strip()[-2048:]
        raise ValueError(detail or f"Git exited with status {result.returncode}.")
    return result.stdout


class GitWorktrees:
    """Manage worktrees under a host-selected directory using Git's own catalog."""

    def __init__(
        self, root: str | Path, config: GitWorktreeConfig | None = None
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.config = config if config is not None else GitWorktreeConfig()

    def _repository_directory(self, cwd: Path) -> Path:
        git_dir = _git(cwd, "rev-parse", "--path-format=absolute", "--git-common-dir")
        common_dir = Path(os.fsdecode(git_dir.rstrip(b"\n"))).resolve()
        name = common_dir.parent.name if common_dir.name == ".git" else common_dir.stem
        identity = sha256(os.fsencode(common_dir)).hexdigest()[:12]
        return self.root / f"{name}-{identity}"

    def _list(self, cwd: Path, managed_root: Path) -> tuple[ServiceWorktree, ...]:
        inventory = _git(cwd, "worktree", "list", "--porcelain", "-z")
        worktrees = []
        for block in inventory.split(b"\0\0"):
            fields = {}
            for field in filter(None, block.split(b"\0")):
                key, _, value = os.fsdecode(field).partition(" ")
                fields[key] = value
            if "worktree" not in fields or "bare" in fields:
                continue
            path = Path(fields["worktree"])
            branch = fields.get("branch")
            worktrees.append(
                ServiceWorktree(
                    path=str(path),
                    branch=branch.removeprefix("refs/heads/") if branch else None,
                    commit=fields.get("HEAD"),
                    managed=path.parent == managed_root,
                    locked="locked" in fields,
                    prunable="prunable" in fields,
                )
            )
        return tuple(worktrees)

    def list(self, cwd: Path) -> tuple[ServiceWorktree, ...]:
        return self._list(cwd, self._repository_directory(cwd))

    def create(
        self,
        cwd: Path,
        branch: str,
        *,
        base: str = "HEAD",
        directory: str | None = None,
    ) -> ServiceWorktree:
        from msgflux.runtime.service.local.files import process_lock  # noqa: PLC0415

        if (
            _git(cwd, "check-ref-format", "--branch", branch).decode().rstrip("\n")
            != branch
        ):
            raise ValueError("Specify an explicit name for the new branch.")
        directory = worktree_directory_name(branch, directory)

        repository_directory = self._repository_directory(cwd)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with process_lock(self.root / ".create.lock") as reservation:
            if reservation is None:
                raise ServiceBusyError(
                    "Another worktree is being created. Try again shortly."
                )
            return self._create(cwd, repository_directory, branch, base, directory)

    def _create(self, cwd, repository_directory, branch, base, directory):
        inventory = self._list(cwd, repository_directory)
        if sum(worktree.managed for worktree in inventory) >= self.config.max_per_repo:
            raise ServiceConflictError(
                f"Managed worktree limit reached ({self.config.max_per_repo} per repo)."
            )
        destination = repository_directory / directory
        if (
            repository_directory.is_symlink()
            or destination.exists()
            or destination.is_symlink()
        ):
            raise ServiceConflictError(
                f"Worktree destination already exists: {destination}"
            )
        commit = _git(
            cwd, "rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}"
        )
        revision = commit.decode().strip()
        repository_directory.mkdir(mode=0o700, exist_ok=True)
        tracked_bytes = self._checkout_bytes(cwd, revision)
        required = self.config.min_free_bytes + tracked_bytes
        free = disk_usage(repository_directory).free
        if free < required:
            raise ServiceConflictError(
                f"Insufficient disk space for a worktree at {destination}. "
                f"Available {free:,} bytes, required {required:,} including reserve."
            )

        try:
            _git(cwd, "worktree", "add", "-b", branch, "--", str(destination), revision)
        except ValueError as error:
            with suppress(ValueError):
                if any(
                    item.path == str(destination)
                    for item in self._list(cwd, repository_directory)
                ):
                    raise ServiceConflictError(
                        f"Git registered {destination}, but checkout setup failed. "
                        f"{error}"
                    ) from error
            if destination.exists():
                raise ServiceConflictError(
                    f"Git left files at {destination} after setup failed. {error}"
                ) from error
            raise
        for worktree in self._list(cwd, repository_directory):
            if worktree.path == str(destination):
                return worktree
        raise ServiceConflictError(
            f"Git did not register the new worktree at {destination}."
        )

    @staticmethod
    def _checkout_bytes(cwd, revision):
        items = _git(cwd, "ls-tree", "-r", "-l", "-z", revision)
        sizes = (
            entry.split(b"\t", 1)[0].split()[-1]
            for entry in items.split(b"\0")
            if entry
        )
        return sum(int(size) for size in sizes if size.isdigit())
