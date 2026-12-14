"""Cursor boundaries in saved conversation pages."""

import pytest

from msgflux._private.chat_items import item_payload
from msgflux.chat_messages import ChatMessages
from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.data.stores.history import history_before


@pytest.mark.parametrize("as_iterator", [False, True])
def test_history_before_excludes_cursor_and_newer_occurrences(as_iterator):
    newest_first = [{"item_id": name} for name in ("a3", "u3", "a2", "u2", "a1", "u1")]
    source = iter(newest_first) if as_iterator else newest_first
    assert [item["item_id"] for item in history_before(source, "a2")] == [
        "u2",
        "a1",
        "u1",
    ]


def test_history_cursor_survives_full_checkpoint_commit(checkpoint_store):
    store = checkpoint_store
    namespace, thread_id, run_id = "agent", "thread", "run"
    history = ChatMessages(thread_id=thread_id, namespace=namespace)
    for turn in range(70):
        history.add_user(f"Prompt {turn}")
        history.add_assistant(f"Answer {turn}")
    state = {"status": "running", "messages": history._to_state()}
    first = store.commit_state(namespace, thread_id, run_id, state)
    recent = store.load_history_page(namespace, thread_id, limit=2)
    assert isinstance(recent.at_item_id, str)
    earlier = store.load_history_page(
        namespace, thread_id, limit=2, at_item_id=recent.at_item_id
    )

    current = store.load_state(namespace, thread_id, run_id)
    rewritten = store.commit_state(
        namespace, thread_id, run_id, current, expected_revision=first.revision
    )
    assert rewritten.revision == first.revision + 1
    assert store.load_history_page(namespace, thread_id, limit=2) == recent
    assert (
        store.load_history_page(
            namespace, thread_id, limit=2, at_item_id=recent.at_item_id
        )
        == earlier
    )

    # Reconstructing the same payloads with new IDs creates new occurrences.
    rebuilt = ChatMessages(
        (
            {key: value for key, value in item.items() if key != "item_id"}
            for item in history
        ),
        namespace=namespace,
        thread_id=thread_id,
    )
    store.commit_state(
        namespace,
        thread_id,
        run_id,
        {"status": "running", "messages": rebuilt._to_state()},
        expected_revision=rewritten.revision,
    )
    with pytest.raises(ValueError, match="at_item_id no longer exists"):
        store.load_history_page(
            namespace, thread_id, limit=2, at_item_id=recent.at_item_id
        )


@pytest.mark.parametrize("codec", ["msgpack", "json"])
@pytest.mark.parametrize("older_turns", [1, 64])
def test_sqlite_history_page_reads_only_requested_occurrences(
    tmp_path, codec, older_turns
):
    store = SQLiteCheckpointStore(tmp_path / "page.db", item_codec=codec)
    try:
        items = [
            {
                "item_id": str(i),
                "role": "assistant" if i % 2 else "user",
                "content": str(i),
            }
            for i in range(older_turns * 2)
        ]
        items[-1]["content"] = "x" * (512 * 1024)
        older = items[-1]
        recent = [
            {"item_id": "u", "role": "user", "content": "prompt"},
            {"item_id": "a", "role": "assistant", "content": [{"text": "same"}]},
            {"item_id": "b", "role": "assistant", "content": [{"text": "same"}]},
        ]
        store.commit_state(
            "agent", "thread", "run", {"messages": {"items": items + recent}}
        )
        # The page boundary is in the manifest. The previous payload must be
        # checked only once the caller requests that older page.
        with store._conn:
            deleted = store._conn.execute(
                "DELETE FROM checkpoint_message_items WHERE item_ref=?",
                (store._item_ref(item_payload(older)),),
            )
            assert deleted.rowcount == 1
        page = store.load_history_page("agent", "thread", limit=1)
        assert page.items == tuple(recent)
        assert page.at_item_id == "u"
        page.items[1]["content"][0]["text"] = "edited"
        assert page.items[2] == recent[2]
        with pytest.raises(ValueError, match="missing or corrupted"):
            store.load_history_page(
                "agent", "thread", limit=1, at_item_id=page.at_item_id
            )
        with pytest.raises(ValueError, match="missing or corrupted"):
            store.load_state("agent", "thread", "run")
        oldest = store.load_history_page("agent", "thread", limit=1, at_item_id="0")
        assert oldest.items == () and oldest.at_item_id is None
    finally:
        store.close()
