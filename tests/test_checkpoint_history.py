"""Cursor boundaries in saved conversation pages."""

import pytest

from msgflux.chat_messages import ChatMessages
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
