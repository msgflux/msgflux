"""Ordered terminal writes that yield when a POSIX TTY applies backpressure."""

import asyncio
import os
from collections import deque
from contextlib import contextmanager, suppress


class TerminalOutput:
    def __init__(self, stream):
        self.stream = stream
        self.fd = None
        self.pending = deque()
        self.offset = 0

    @contextmanager
    def opened(self):
        fd = None
        if os.name == "posix":
            with suppress(OSError, ValueError):
                candidate = self.stream.fileno()
                if os.isatty(candidate):
                    fd = candidate
        if fd is None:
            yield
            return

        blocking = os.get_blocking(fd)
        os.set_blocking(fd, False)
        self.fd = fd
        try:
            yield
        finally:
            self.fd = None
            self.pending.clear()
            self.offset = 0
            os.set_blocking(fd, blocking)

    def write(self, text):
        if not text:
            return
        if self.fd is None:
            self.stream.write(text)
            self.stream.flush()
        else:
            encoding = self.stream.encoding or "utf-8"
            errors = self.stream.errors or "strict"
            self.pending.append(text.encode(encoding, errors))

    @contextmanager
    def blocking(self):
        fd = self.fd
        if fd is None:
            yield
            return
        os.set_blocking(fd, True)
        try:
            yield
        finally:
            os.set_blocking(fd, False)

    async def drain(self):
        fd = self.fd
        while self.pending:
            frame = self.pending[0]
            try:
                written = os.write(fd, memoryview(frame)[self.offset :])
            except BlockingIOError:
                await self._wait_writable(fd)
                continue
            self.offset += written
            if self.offset == len(frame):
                self.pending.popleft()
                self.offset = 0

    @staticmethod
    async def _wait_writable(fd):
        loop = asyncio.get_running_loop()
        ready = asyncio.Event()
        loop.add_writer(fd, ready.set)
        try:
            await ready.wait()
        finally:
            loop.remove_writer(fd)
