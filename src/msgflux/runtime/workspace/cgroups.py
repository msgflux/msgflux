"""Per-command process containment on delegated Linux cgroup v2 hosts."""

import asyncio
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

_ROOT = Path("/sys/fs/cgroup")
_PREFIX = "msgflux-command-"
_JOIN = """\
import os, sys
join, report = map(int, sys.argv[1:3])
os.set_inheritable(report, False)
try:
    os.write(join, str(os.getpid()).encode())
    os.close(join)
    os.execvpe(sys.argv[3], sys.argv[4:], os.environ)
except OSError as error:
    os.write(report, str(error.errno).encode())
    sys.exit(127)
"""


def _boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()


class CommandCgroup:
    def __init__(self, path, device, inode, boot_id):
        self.path = path
        self.device = device
        self.inode = inode
        self.boot_id = boot_id

    @classmethod
    def create(cls):
        """Return None when the host has no writable cgroup delegation."""
        if (
            not sys.platform.startswith("linux")
            or not (_ROOT / "cgroup.controllers").is_file()
        ):
            return None
        try:
            membership = os.fsdecode(Path("/proc/self/cgroup").read_bytes())
            relative = next(
                (
                    line[3:]
                    for line in membership.splitlines()
                    if line.startswith("0::")
                ),
                None,
            )
            if relative is None:
                return None
            parent = _ROOT / relative.lstrip("/")
            if ".." in parent.parts or not os.access(parent / "cgroup.procs", os.W_OK):
                return None
            boot = _boot_id()
            path = parent / f"{_PREFIX}{uuid4().hex}"
            path.mkdir()
        except OSError:
            return None
        try:
            if not all(
                os.access(path / name, os.W_OK)
                for name in ("cgroup.kill", "cgroup.procs")
            ):
                path.rmdir()
                return None
            info = path.stat()
            return cls(path, info.st_dev, info.st_ino, boot)
        except OSError:
            path.rmdir()
            raise

    @classmethod
    def from_record(cls, record):
        path = Path(record["path"])
        if (
            not path.is_relative_to(_ROOT)
            or ".." in path.parts
            or not path.name.startswith(_PREFIX)
            or record["boot_id"] != _boot_id()
        ):
            raise ValueError(
                "Recorded command cgroup identity does not match this host"
            )
        return cls(path, record["device"], record["inode"], record["boot_id"])

    def record(self):
        return {
            "path": str(self.path),
            "device": self.device,
            "inode": self.inode,
            "boot_id": self.boot_id,
        }

    @contextmanager
    def _open(self, name, flags):
        directory = os.open(self.path, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            info = os.fstat(directory)
            if (info.st_dev, info.st_ino) != (self.device, self.inode):
                raise ValueError("Recorded command cgroup has been replaced")
            fd = os.open(name, flags | os.O_NOFOLLOW, dir_fd=directory)
            try:
                yield fd
            finally:
                os.close(fd)
        finally:
            os.close(directory)

    async def spawn(self, argv, *, executable, **kwargs):
        # Enter containment before any workspace code can run or fork.
        error_read, error_write = os.pipe()
        try:
            try:
                with self._open("cgroup.procs", os.O_WRONLY) as fd:
                    process = await asyncio.create_subprocess_exec(
                        sys.executable,
                        "-I",
                        "-S",
                        "-c",
                        _JOIN,
                        str(fd),
                        str(error_write),
                        executable or argv[0],
                        *argv,
                        pass_fds=(fd, error_write),
                        **kwargs,
                    )
            finally:
                os.close(error_write)
            # exec closes the error pipe immediately on success, even when
            # the actual command will keep running for minutes.
            error = await _read_launch_error(error_read)
            if error:
                await process.communicate()
                code = int(error)
                raise OSError(code, os.strerror(code), executable or argv[0])
            return process
        finally:
            os.close(error_read)

    def populated(self):
        with self._open("cgroup.events", os.O_RDONLY) as fd:
            values = dict(
                line.split() for line in os.read(fd, 4096).decode("ascii").splitlines()
            )
        populated = values.get("populated")
        if populated not in {"0", "1"}:
            raise ValueError("Invalid command cgroup population state")
        return populated == "1"

    def kill(self):
        with self._open("cgroup.kill", os.O_WRONLY) as fd:
            os.write(fd, b"1")

    async def close(self):
        try:
            self.kill()
            await self.wait_empty()
            self.path.rmdir()
        except FileNotFoundError:
            # A concurrent host cleanup can remove only an empty cgroup.
            if self.path.exists():
                raise

    async def wait_empty(self):
        # The kernel delivers SIGKILL asynchronously. Do not certify termination
        # or remove the directory until it reports an empty cgroup subtree.
        async with asyncio.timeout(3):
            while self.populated():
                await asyncio.sleep(0.025)


async def _read_launch_error(fd):
    loop = asyncio.get_running_loop()
    result = loop.create_future()
    os.set_blocking(fd, False)

    def readable():
        loop.remove_reader(fd)
        try:
            result.set_result(os.read(fd, 32))
        except OSError as error:
            result.set_exception(error)

    loop.add_reader(fd, readable)
    try:
        return await result
    finally:
        loop.remove_reader(fd)
