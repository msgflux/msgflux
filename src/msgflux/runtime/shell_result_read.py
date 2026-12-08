"""Stream a text field from the canonical compact shell-result artifact."""

import io
import re

import msgspec

_STRING_SPECIAL = re.compile(rb'["\\]')
_HEADER = b'{"results":['
_FIELDS = {
    b"sta": (b'tus":', b"status"),
    b"ret": (b'urncode":', b"returncode"),
    b"std": None,
}


class _ShellArtifact:
    def __init__(self, stream):
        self.stream = stream
        self.buffer = b""
        self.position = 0

    def _available(self):
        if self.position == len(self.buffer):
            self.buffer = self.stream.read(16 * 1024)
            self.position = 0
        return len(self.buffer) - self.position

    def _take(self, count):
        data = bytearray()
        while count:
            length = min(count, self._available())
            if not length:
                raise ValueError("Incomplete shell result artifact")
            start = self.position
            self.position += length
            data.extend(self.buffer[start : self.position])
            count -= length
        return bytes(data)

    def _expect(self, token):
        if self._take(len(token)) != token:
            raise ValueError("Expected a structured shell result artifact")

    def _string(self, *, emit):
        self._expect(b'"')
        while self._available():
            match = _STRING_SPECIAL.search(self.buffer, self.position)
            end = match.start() if match is not None else len(self.buffer)
            if emit and self.position < end:
                yield self.buffer[self.position : end]
            self.position = end
            if match is None:
                continue
            if self._take(1) == b'"':
                return
            escape = self._take(1)
            if escape == b"u":
                escape += self._take(4)
                if 0xD800 <= int(escape[1:], 16) <= 0xDBFF:
                    escape += self._take(6)
            if emit:
                yield msgspec.json.decode(b'"\\' + escape + b'"', type=str).encode()
        raise ValueError("Incomplete string in shell result artifact")

    def _field(self):
        prefix = self._take(3)
        if prefix not in _FIELDS:
            raise ValueError("Unexpected field in shell result artifact")
        if entry := _FIELDS[prefix]:
            suffix, field = entry
            self._expect(suffix)
            return field
        channel = prefix + self._take(3)
        if channel not in {b"stdout", b"stderr"}:
            raise ValueError("Unexpected field in shell result artifact")
        self._expect(b'":')
        return channel

    def _skip_returncode(self):
        first = self._take(1)
        if first == b"n":
            self._expect(b"ull")
            return
        if first not in b"-0123456789":
            raise ValueError("Invalid return code in shell result artifact")
        while self._available() and self.buffer[self.position] in b"0123456789":
            self.position += 1

    def chunks(self, command, channel):
        self._expect(_HEADER)
        for index in range(1, command + 1):
            start = self._take(1)
            if start == b"]":
                break
            if start != b"{":
                raise ValueError("Expected a command in shell result artifact")
            for _ in range(4):
                self._expect(b'"')
                field = self._field()
                if field == b"returncode":
                    self._skip_returncode()
                elif index == command and field == channel:
                    yield from self._string(emit=True)
                    return
                else:
                    yield from self._string(emit=False)
                separator = self._take(1)
                if separator == b"}":
                    break
                if separator != b",":
                    raise ValueError(
                        "Expected a field separator in shell result artifact"
                    )
            if index == command or self._take(1) != b",":
                break
        raise ValueError(
            f"Shell result has no command {command} with this output channel"
        )


class _ChunkStream(io.RawIOBase):
    def __init__(self, chunks):
        self.chunks = chunks
        self.pending = memoryview(b"")

    def readable(self):
        return True

    def readinto(self, buffer):
        output = memoryview(buffer)
        read = 0
        while read < len(output):
            if not self.pending:
                chunk = next(self.chunks, None)
                if chunk is None:
                    break
                self.pending = memoryview(chunk)
            size = min(len(self.pending), len(output) - read)
            output[read : read + size] = self.pending[:size]
            self.pending = self.pending[size:]
            read += size
        return read


def shell_channel_stream(stream, command, channel):
    """Expose one original UTF-8 channel through bounded binary reads."""
    chunks = _ShellArtifact(stream).chunks(command, channel.encode("ascii"))
    return io.BufferedReader(_ChunkStream(chunks))
