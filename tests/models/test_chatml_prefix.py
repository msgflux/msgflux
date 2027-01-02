"""Lifetime and projection invariants of the async ChatML prefix cache."""

import asyncio
import gc
import sys
import weakref

import msgspec
import pytest

from msgflux._private.history_copy import HistoryPrefix
from msgflux.models.chat import chatml_prefix as prefix


@pytest.mark.asyncio
async def test_idle_expiry_keeps_inflight_upload_alive():
    cache = prefix._Cache(ttl=0.01)
    owner = HistoryPrefix()
    parts = (b"[", "large" * 500, b"]")
    cache.put(owner, 1, parts, asyncio.get_running_loop())
    await asyncio.sleep(0.05)
    assert not cache.entries and cache.used == 0
    assert not owner.upload.parts
    assert parts[1] == "large" * 500


@pytest.mark.asyncio
async def test_budget_renewal_and_owner_lifetime(monkeypatch):
    loop = asyncio.get_running_loop()
    now = 0
    monkeypatch.setattr(prefix, "monotonic", lambda: now)
    cache = prefix._Cache(ttl=300)
    a, b, c = HistoryPrefix(), HistoryPrefix(), HistoryPrefix()
    parts = (b'[{"role":"user"}]',)
    cache.put(a, 1, parts, loop)
    cache.budget = cache.used * 2
    cache.put(b, 1, parts, loop)
    now = 299
    assert cache.get(a.upload, loop) is parts
    cache.put(c, 1, parts, loop)
    assert cache.used == cache.budget
    assert not b.upload.parts
    now = 301
    assert cache.get(a.upload, loop) is parts
    before = weakref.ref(a.upload)
    a.drop_sizes()
    del c
    gc.collect()
    assert before() is None and cache.used == 0
    cache.put(b, 1, (b"x" * cache.budget,), loop)
    assert not cache.entries


@pytest.mark.asyncio
async def test_incremental_projection_keeps_tool_groups_and_invalidates(monkeypatch):
    from msgflux.chat_messages import ChatMessages

    guard = pytest.importorskip("msgspec_ext.json_guard")
    if not hasattr(guard, "chatml_json_parts"):
        pytest.skip("Native ChatML parts unavailable")
    cache = prefix._Cache()
    monkeypatch.setattr(prefix, "_cache", cache)
    history = ChatMessages()
    owner = history._prefix
    owner.sized_upload = True
    lengths = []

    def project(items, minimum, sizes):
        lengths.append(len(items))
        return guard.chatml_json_parts(items, minimum, sizes)

    def check():
        items = history._owned_items
        parts = prefix.project_parts(items, owner, project, 512)
        assert b"".join(
            msgspec.json.encode(p) if type(p) is str else p for p in parts
        ) == msgspec.json.encode(guard.project_chatml(items))

    history.add_user("hello")
    check()
    check()
    assert lengths == [1]
    history.append(
        {
            "type": "message",
            "role": "assistant",
            "content": "reading",
            "visibility": "commentary",
        }
    )
    check()
    call = {"type": "function_call", "name": "read", "arguments": "{}", "call_id": "a"}
    history.append(call)
    check()
    history.append(dict(call, call_id="b"))
    check()
    history.add_tool("a", "🌍" * 600)
    check()
    history.add_tool("b", "done")
    check()
    assert lengths == [1, 1, 2, 3, 4, 1]
    assert owner.upload.count == len(history)
    parts = owner.upload.parts
    assert cache.used == (
        prefix._ENTRY_OVERHEAD
        + sys.getsizeof(parts)
        + sum(sys.getsizeof(p) for p in parts if type(p) is bytes)
    )
    assert history.copy()._prefix.upload is None
    history[0]["content"] = "edited"
    assert owner.upload is None and not cache.entries
