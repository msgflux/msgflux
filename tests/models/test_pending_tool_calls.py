from collections import UserDict

import pytest

from msgflux.chat_messages import ChatMessages, _pending_tool_calls
from msgflux.models.codecs import tool_transport


@pytest.mark.parametrize("fallback", [False, True])
def test_pending_calls_preserve_native_order_and_identity(monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(tool_transport, "_pending_records", None)
    records = [
        {"type": "function_call_output", "call_id": "missing"},
        {"type": "function_call", "call_id": "a"},
        {"type": "shell_call", "id": "b"},
        {"type": "apply_patch_call", "call_id": "a"},
        {"type": "function_call", "call_id": "", "id": "c"},
    ]
    pending = tool_transport.pending_tool_calls(records)
    assert list(pending) == ["a", "b", "c"]
    assert pending["a"] is records[3]
    assert pending["b"] is records[2]
    records.extend(
        [
            {"type": "apply_patch_call_output", "call_id": "a"},
            {"type": "shell_call_output", "call_id": "b"},
            {"type": "function_call", "call_id": "a"},
        ]
    )
    assert list(tool_transport.pending_tool_calls(records)) == ["c", "a"]
    custom = UserDict(type="function_call", call_id=0, id="d")
    records.extend([None, custom])
    assert tool_transport.pending_tool_calls(records)["d"] is custom
    assert tool_transport.pending_tool_calls(iter(records))["d"] is custom


def test_private_history_reuses_only_closed_prefix(monkeypatch):
    starts = []
    native = tool_transport._pending_records

    def scan(rows, start, *args):
        starts.append(start)
        if native is not None:
            return native(rows, start, *args)
        # Exercise the caller's invalidation protocol on older wheels.
        through = max(
            i
            for i in range(start, len(rows) + 1)
            if not tool_transport.pending_tool_calls(iter(rows[:i]))
        )
        return through, tool_transport.pending_tool_calls(iter(rows[start:]))

    monkeypatch.setattr(tool_transport, "_pending_records", scan)
    chat = ChatMessages()
    chat.add_user("hello")
    chat.append({"type": "function_call", "call_id": "a"})
    chat.append({"type": "function_call", "call_id": "b"})
    assert list(_pending_tool_calls(chat)) == ["a", "b"]
    chat.add_tool("b", "done")
    assert list(_pending_tool_calls(chat)) == ["a"]
    chat.add_tool("a", "done")
    assert not _pending_tool_calls(chat)
    chat.append({"type": "function_call", "call_id": "c"})
    assert list(_pending_tool_calls(chat)) == ["c"]
    assert starts == [0, 1, 1, 5]
    chat._prefix.invalidate_item(2)
    assert list(_pending_tool_calls(chat)) == ["c"]
    assert starts[-1] == 0
    retained = chat[4]
    assert list(_pending_tool_calls(chat)) == ["c"]
    retained["call_id"] = "other"
    assert list(_pending_tool_calls(chat)) == ["a", "c"]
    assert starts[-2:] == [0, 0]
