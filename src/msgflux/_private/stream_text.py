"""Bounded batches of streaming fragments shared by provider and history builders."""

import msgspec

_DELTA_BATCH_SIZE = 256


class StreamText(msgspec.Struct):
    """Keep at most one batch of individual deltas between snapshots."""

    fragments: list[str] = msgspec.field(default_factory=list)
    batches: list[str] = msgspec.field(default_factory=list)

    def append(self, text: str) -> None:
        self.fragments.append(text)
        if len(self.fragments) == _DELTA_BATCH_SIZE:
            self.batches.append("".join(self.fragments))
            self.fragments.clear()

    def value(self) -> str:
        """Consolidate the prefix so repeated reads reuse the immutable string."""
        if not self.batches and len(self.fragments) == 1:
            return self.fragments[0]
        if self.fragments:
            self.batches.append("".join(self.fragments))
        text = "".join(self.batches)
        self.batches.clear()
        self.fragments[:] = [text]
        return text

    def __deepcopy__(self, memo):
        return self.value()


def append_text(previous: str | StreamText, delta: str) -> str | StreamText:
    """Keep whole values as strings until a second fragment arrives."""
    if not delta:
        return previous
    if isinstance(previous, StreamText):
        previous.append(delta)
        return previous
    return StreamText([previous, delta]) if previous else delta
