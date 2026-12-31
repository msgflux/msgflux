"""Build coherent provider-neutral history items from streaming deltas."""

from __future__ import annotations

import threading
from typing import Any, Mapping

from msgflux._private.history_copy import copy_history
from msgflux._private.stream_text import StreamText, append_text


def _append_text(item, key, delta):
    item[key] = append_text(item.get(key, ""), delta)


class _ToolArguments(StreamText, kw_only=True):
    """Serialize reads by the tool aggregator with appends and checkpoints."""

    lock: Any

    def value(self) -> str:
        with self.lock:
            return super().value()


class ChatStreamAccumulator:
    """Accumulate stream deltas without exposing partial items to checkpoints.

    Deltas remain available through ``ModelStreamResponse`` as they arrive. This
    class only produces the ordered, coherent items committed when the stream
    reaches a completion, failure, or interruption boundary.
    """

    def __init__(self, *, lock=None) -> None:
        self._items: list[dict[str, Any]] = []
        self._tool_calls: dict[int, dict[str, Any]] = {}
        self._reasoning_items: dict[str, dict[str, Any]] = {}
        self._response_messages: dict[int, dict[str, Any]] = {}
        self._lock = lock if lock is not None else threading.RLock()
        self._output_item: dict[str, Any] | None = None

    def add_text(self, delta: str, *, role: str = "assistant") -> None:
        if not delta:
            return
        with self._lock:
            if self._items and self._items[-1].get("type") == "message":
                current = self._items[-1]
                if current.get("role") == role and isinstance(
                    current.get("content"), (str, StreamText)
                ):
                    if current is self._output_item:
                        self.detach_output()
                    _append_text(current, "content", delta)
                    return
            self._items.append({"type": "message", "role": role, "content": delta})

    def detach_output(self) -> None:
        """Freeze the history prefix before the two writers diverge."""
        if self._output_item is not None:
            self._output_item["content"] = self._output_item["content"].value()
            self._output_item = None

    def append_output(self, parts: list, delta: Any, *, history: bool) -> None:
        """Append under the shared response lock, keeping one list while aligned."""
        if delta is None:
            return
        if not isinstance(delta, (str, bytes)):
            raise TypeError(
                "ModelStreamResponse only supports `str` or `bytes` chunks, "
                f"got `{type(delta).__name__}`."
            )
        first = parts[0]
        if first is not None and not isinstance(
            first, str if isinstance(delta, str) else bytes
        ):
            raise TypeError(
                "ModelStreamResponse received mixed chunk types: "
                f"`{type(first).__name__}` then `{type(delta).__name__}`."
            )
        record = history and isinstance(delta, str) and bool(delta)
        last = self._items[-1] if self._items else None
        if self._output_item is not None:
            if record and last is self._output_item:
                parts.append(delta)
                return
            self.detach_output()
        if first is None:
            parts[0] = delta
            if record and (last is None or last.get("type") != "message"):
                # The response already retains these fragments for data reads.
                # StreamText snapshots compact this same list under our lock.
                self._output_item = {
                    "type": "message",
                    "role": "assistant",
                    "content": StreamText(parts),
                }
                self._items.append(self._output_item)
                return
        else:
            parts.append(delta)
        if record:
            self.add_text(delta)

    def begin_response_message(
        self,
        index: int,
        *,
        role: str = "assistant",
        phase: str | None = None,
        provider: str,
        api_mode: str,
        provider_state: Mapping[str, Any] | None = None,
    ) -> None:
        """Start a native Responses message before its text deltas arrive."""
        with self._lock:
            item = self._response_messages.get(index)
            if item is None:
                item = {
                    "type": "message",
                    "role": role,
                    "content": [],
                    "provider_state": {
                        "provider": provider,
                        "api_mode": api_mode,
                        "data": copy_history(dict(provider_state or {})),
                    },
                }
                if phase is not None:
                    item["phase"] = phase
                self._response_messages[index] = item
                self._items.append(item)

    def add_response_text(self, index: int, delta: str) -> None:
        """Append an output-text delta while retaining its message boundary."""
        if not delta:
            return
        with self._lock:
            item = self._response_messages.get(index)
            if item is None:
                self.add_text(delta)
                return
            content = item["content"]
            if content and content[-1].get("type") == "output_text":
                _append_text(content[-1], "text", delta)
            else:
                content.append({"type": "output_text", "text": delta})

    def mark_response_message_visibility(self, index: int, visibility: str) -> None:
        """Tag presentation without changing the provider message or phase."""
        with self._lock:
            item = self._response_messages.get(index)
            if item is not None:
                item["visibility"] = visibility

    def finish_response_message(
        self,
        index: int,
        *,
        role: str = "assistant",
        phase: str | None = None,
        provider: str,
        api_mode: str,
        provider_state: Mapping[str, Any] | None = None,
        content: Any = None,
    ) -> None:
        """Finalize native message identity without duplicating streamed text."""
        self.begin_response_message(
            index,
            role=role,
            phase=phase,
            provider=provider,
            api_mode=api_mode,
            provider_state=provider_state,
        )
        with self._lock:
            item = self._response_messages[index]
            if phase is not None:
                item["phase"] = phase
            state = item["provider_state"]["data"]
            state.update(copy_history(dict(provider_state or {})))
            if not item["content"] and content is not None:
                item["content"] = copy_history(content)

    def add_reasoning(
        self,
        delta: str | None = None,
        *,
        summary: str | None = None,
        provider: str | None = None,
        api_mode: str | None = None,
        codec: str | None = None,
        provider_state: Any = None,
        item_id: str | None = None,
    ) -> None:
        if delta is None and summary is None and provider_state is None:
            return
        with self._lock:
            item = self._select_reasoning_item(
                item_id=item_id,
                state_only=provider_state is not None
                and delta is None
                and summary is None,
            )
            if item_id:
                self._reasoning_items[item_id] = item
            if delta:
                _append_text(item, "text", delta)
            if summary:
                _append_text(item, "summary", summary)
            if provider_state is not None:
                existing = item.get("provider_state")
                if (
                    isinstance(existing, dict)
                    and existing.get("provider") == provider
                    and existing.get("api_mode") == api_mode
                    and existing.get("codec") == codec
                    and isinstance(existing.get("data"), list)
                    and isinstance(provider_state, list)
                ):
                    existing["data"].extend(copy_history(provider_state))
                else:
                    item["provider_state"] = {
                        "provider": provider,
                        **({"api_mode": api_mode} if api_mode is not None else {}),
                        **({"codec": codec} if codec is not None else {}),
                        "data": copy_history(provider_state),
                    }

    def _select_reasoning_item(
        self,
        *,
        item_id: str | None,
        state_only: bool,
    ) -> dict[str, Any]:
        item = self._reasoning_items.get(item_id) if item_id else None
        if item is not None:
            return item
        if self._items and self._items[-1].get("type") == "reasoning":
            return self._items[-1]
        if state_only:
            item = next(
                (
                    candidate
                    for candidate in reversed(self._items)
                    if candidate.get("type") == "reasoning"
                    and "provider_state" not in candidate
                ),
                None,
            )
            if item is not None:
                return item
        item = {"type": "reasoning", "role": "assistant"}
        self._items.append(item)
        return item

    def add_tool_call_delta(
        self,
        index: int,
        *,
        call_id: str | None = None,
        name: str | None = None,
        arguments: str | None = None,
        provider: str | None = None,
        api_mode: str | None = None,
        provider_state: Any = None,
        replace_arguments: bool = False,
    ) -> None:
        self._append_tool_call(
            index,
            call_id,
            name,
            arguments,
            provider,
            api_mode,
            provider_state,
            replace_arguments=replace_arguments,
        )

    def _append_tool_call(
        self,
        index,
        call_id,
        name,
        arguments,
        provider=None,
        api_mode=None,
        provider_state=None,
        *,
        replace_arguments=False,
    ) -> str | StreamText:
        """Share the pending value only with the model's private aggregator."""
        with self._lock:
            item = self._tool_calls.get(index)
            if item is None:
                item = {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": name,
                    "arguments": "",
                }
                self._tool_calls[index] = item
                self._items.append(item)
            elif call_id:
                item["call_id"] = call_id
            if name:
                item["name"] = name
            if arguments is not None:
                if replace_arguments or not item["arguments"]:
                    item["arguments"] = arguments
                elif arguments:
                    value = item["arguments"]
                    if not isinstance(value, _ToolArguments):
                        value = item["arguments"] = _ToolArguments(
                            [value], lock=self._lock
                        )
                    value.append(arguments)
            if provider_state is not None:
                item["provider_state"] = {
                    "provider": provider,
                    **({"api_mode": api_mode} if api_mode is not None else {}),
                    "data": copy_history(provider_state),
                }
            return item["arguments"]

    def add_item(self, item: Mapping[str, Any]) -> None:
        with self._lock:
            self._items.append(copy_history(dict(item)))

    def add_tool_commentary(self, content: str, *, item_id: str | None = None) -> None:
        """Retain Chat Completions content before its tool calls for replay."""
        if not content:
            return
        with self._lock:
            index = next(
                (
                    index
                    for index, item in enumerate(self._items)
                    if item.get("type") == "function_call"
                ),
                len(self._items),
            )
            item = {
                "type": "message",
                "role": "assistant",
                "content": content,
                "visibility": "commentary",
            }
            if item_id is not None:
                item["item_id"] = item_id
            self._items.insert(index, item)

    def attach_native_assistant(
        self,
        *,
        provider: str,
        api_mode: str,
        provider_state: Mapping[str, Any],
    ) -> None:
        """Attach provider-native assistant state to one replayable item.

        Tool turns keep the native state on the first function call so later
        calls merge into the same assistant message. Text turns keep it on the
        assistant message. Accumulated text messages are removed because the
        native state already carries the ordered assistant content.
        """
        with self._lock:
            state = {
                "provider": provider,
                "api_mode": api_mode,
                "data": copy_history(dict(provider_state)),
            }
            function_calls = [
                item for item in self._items if item.get("type") == "function_call"
            ]
            if function_calls:
                target = function_calls[0]
                self._items = [
                    item for item in self._items if item.get("type") != "message"
                ]
            else:
                target = next(
                    (
                        item
                        for item in reversed(self._items)
                        if item.get("type") == "message"
                        and item.get("role") == "assistant"
                    ),
                    None,
                )
                if target is None:
                    target = {"type": "message", "role": "assistant", "content": ""}
                    self._items.append(target)
                else:
                    self._items = [
                        item
                        for item in self._items
                        if item is target
                        or not (
                            item.get("type") == "message"
                            and item.get("role") == "assistant"
                        )
                    ]
            if self._output_item is not target:
                self._output_item = None
            target["provider_state"] = state

    def _snapshot_items(self) -> list[dict[str, Any]]:
        """Detach flat deltas under the accumulator lock without a copy memo."""
        items = []
        for item in self._items:
            current = item.copy()
            for key, value in item.items():
                if type(key) is not str:
                    return copy_history(self._items)
                if type(value) is str or value is None:
                    continue
                if type(value) is StreamText or type(value) is _ToolArguments:
                    current[key] = value.value()
                else:
                    # Copy the entire graph to preserve aliases and custom hooks.
                    return copy_history(self._items)
            items.append(current)
        return items

    def snapshot(
        self,
        *,
        fallback_output: Any = None,
        fallback_reasoning: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return a stable copy, filling values set directly by old providers."""
        with self._lock:
            items = self._snapshot_items()
        if fallback_reasoning and not any(
            item.get("type") == "reasoning" for item in items
        ):
            items.insert(
                0,
                {
                    "type": "reasoning",
                    "role": "assistant",
                    "text": fallback_reasoning,
                },
            )
        if isinstance(fallback_output, str) and not any(
            item.get("type") == "message" and item.get("role") == "assistant"
            for item in items
        ):
            items.append(
                {
                    "type": "message",
                    "role": "assistant",
                    "content": fallback_output,
                }
            )
        return items
