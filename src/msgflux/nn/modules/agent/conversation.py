# ruff: noqa: A001, A002

import asyncio
import contextvars
import warnings
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from typing import (
    TYPE_CHECKING,
    Any,
    List,
    Mapping,
    Optional,
    Tuple,
    Union,
)

import msgspec

from msgflux._private.checkpoint_write import (
    HistoryStamp,
    accept_append,
    advance_revision,
    append_checkpoint,
    commit_tracker,
    invalidate_tracker,
    plan_append,
    select_async_append,
    tracker_from_commit,
    tracker_snapshot,
)
from msgflux._private.history_copy import (
    HistoryPrefix,
    IDWindow,
    StreamFormat,
    copy_history_tree,
)
from msgflux._private.model_metadata import (
    last_model_configuration,
    last_model_metadata,
    model_configuration_from_history,
)
from msgflux._private.response_metadata import attach_response_metadata
from msgflux.chat_messages import ChatMessages, _history_for_read, _pending_tool_calls
from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.data.stores._json import is_plain_json
from msgflux.exceptions import (
    AbortRequestedError,
    TaskInterruptRequestedError,
    TaskPauseRequestedError,
)
from msgflux.models.configuration import ModelConfiguration
from msgflux.models.gateway import ModelGateway
from msgflux.models.response import ModelResponse, ModelStreamResponse
from msgflux.models.tool_transport import native_item_types
from msgflux.models.types import reasoning_effort_from_history
from msgflux.nn.hooks.events import (
    NotificationContext,
)
from msgflux.nn.modules.agent.lifecycle import (
    _can_transfer_store_history,
    _seal_terminal_steering,
)
from msgflux.runtime.agent_inbox import (
    AgentInbox,
    AgentNotification,
)
from msgflux.runtime.agent_run import AgentRun, get_agent_run
from msgflux.runtime.context import (
    ExecutionScope,
    _get_history_origin,
    _HistoryOrigin,
    get_execution_context,
    new_run_id,
    new_thread_id,
)
from msgflux.runtime.events import EventType, emit_event
from msgflux.tools.runtime import ToolOutcome
from msgflux.utils.console import cprint
from msgflux.utils.msgspec import lossless_json_roundtrip, msgspec_dumps
from msgflux.utils.time import utc_now_isoformat
from msgflux.utils.xml import apply_xml_tags

if TYPE_CHECKING:
    pass
from msgflux.nn.modules.agent.context import (
    _CURRENT_AGENT_CONTEXT,
    _require_lifecycle_payload,
)

_TASK_RESULT_UNSET = object()


def _checkpoint_selection(
    *,
    namespace: str,
    thread_id: str,
    run_id: str | None,
    current_exists: bool,
    origin: _HistoryOrigin | None,
    allow_latest: bool = True,
) -> tuple[str, str | None]:
    if current_exists and run_id is not None:
        return "current", run_id
    if (
        origin is not None
        and origin.namespace == namespace
        and origin.thread_id == thread_id
    ):
        if origin.run_id != run_id:
            return "fresh", None
        if origin.source_run_id is None:
            return "fresh", None
        return "source", origin.source_run_id
    return ("latest", None) if allow_latest else ("fresh", None)


def _select_checkpoint_state(
    store: Any,
    namespace: str,
    thread_id: str,
    run_id: str | None,
    origin: _HistoryOrigin | None,
    *,
    allow_latest: bool = True,
    allow_current: bool = True,
    prefix: HistoryPrefix | None = None,
) -> Mapping[str, Any] | None:
    current = (
        store.load_state(namespace, thread_id, run_id) if run_id is not None else None
    )
    selection, selected_run_id = _checkpoint_selection(
        namespace=namespace,
        thread_id=thread_id,
        run_id=run_id,
        current_exists=current is not None,
        origin=origin,
        allow_latest=allow_latest,
    )
    if selection == "current":
        return current if allow_current else None
    if selection == "fresh":
        return None
    if prefix is not None:
        state = store._load_agent_checkpoint(
            namespace,
            thread_id,
            selected_run_id if selection == "source" else None,
            prefix,
        )
    elif selection == "source":
        state = store.load_state(namespace, thread_id, selected_run_id)
    else:
        return store.load_latest_run(namespace, thread_id)
    if selection == "source" and state is None:
        raise _missing_origin_checkpoint(namespace, thread_id, selected_run_id)
    return state


async def _aselect_checkpoint_state(
    store: Any,
    namespace: str,
    thread_id: str,
    run_id: str | None,
    origin: _HistoryOrigin | None,
    *,
    allow_latest: bool = True,
    allow_current: bool = True,
    prefix: HistoryPrefix | None = None,
) -> Mapping[str, Any] | None:
    current = (
        await _aload_checkpoint(store, namespace, thread_id, run_id)
        if run_id is not None
        else None
    )
    selection, selected_run_id = _checkpoint_selection(
        namespace=namespace,
        thread_id=thread_id,
        run_id=run_id,
        current_exists=current is not None,
        origin=origin,
        allow_latest=allow_latest,
    )
    if selection == "current":
        return current if allow_current else None
    if selection == "fresh":
        return None
    if selection == "source":
        state = await _aload_checkpoint(
            store, namespace, thread_id, selected_run_id, prefix=prefix
        )
        if state is None:
            raise _missing_origin_checkpoint(namespace, thread_id, selected_run_id)
        return state
    return await _aload_checkpoint(store, namespace, thread_id, prefix=prefix)


async def _aload_checkpoint(store, namespace, thread_id, run_id=None, *, prefix=None):
    if type(store) is SQLiteCheckpointStore and store._can_transfer_history():
        return await store._aload_checkpoint(
            namespace, thread_id, run_id, prefix=prefix
        )
    if run_id is not None:
        if hasattr(store, "aload_state"):
            return await store.aload_state(namespace, thread_id, run_id)
        return store.load_state(namespace, thread_id, run_id)
    return (
        await store.aload_latest_run(namespace, thread_id)
        if hasattr(store, "aload_latest_run")
        else store.load_latest_run(namespace, thread_id)
    )


def _missing_origin_checkpoint(
    namespace: str, thread_id: str, run_id: str
) -> RuntimeError:
    return RuntimeError(
        f"Expected checkpoint run `{run_id}` for agent `{namespace}` in thread "
        f"`{thread_id}`, but it was not found."
    )


def _checkpoint_command_receipts(state):
    """Receipts whose reconciliation may need the checkpoint message history."""
    return state.get("runtime", {}).get("extensions", {}).get("command_receipts", [])


def _checkpoint_message_state(
    state: Mapping[str, Any], *, decoded=False
) -> dict[str, Any]:
    """Check the timeline shape before resume hooks or runtime restoration."""
    if not isinstance(state, Mapping):
        raise ValueError("Checkpoint state must be a mapping.")
    messages = state.get("messages", {})
    if not isinstance(messages, Mapping):
        raise ValueError("Checkpoint messages must be a mapping.")
    items = messages.get("items", [])
    if not isinstance(items, list):
        raise ValueError("Checkpoint messages `items` must be a list.")
    if not decoded and any(
        type(item) is not dict and not isinstance(item, Mapping) for item in items
    ):
        raise ValueError("Checkpoint message items must be mappings.")
    normalized = dict(messages)
    normalized["items"] = items
    return normalized


def _can_transfer_history(store, agent) -> bool:
    """Require a reader that opts in and validators that do not retain state."""
    return (
        _can_transfer_store_history(store)
        and agent._validated_checkpoint_messages
        is AgentConversationMixin._validated_checkpoint_messages
        and agent._validate_checkpoint_command_receipts
        is AgentConversationMixin._validate_checkpoint_command_receipts
        and getattr(agent._validate_checkpoint_workspace, "__func__", None)
        is AgentConversationMixin._validate_checkpoint_workspace
        and getattr(agent._restore_agent_run, "__func__", None)
        is AgentConversationMixin._restore_agent_run
    )


def _detach_model_preference(state):
    return {**state, "model_preference": deepcopy(state["model_preference"])}


def _tracker_after_commit(
    committed, store, messages, status, *, stamp=None, snapshot=None
):
    if stamp is not None and committed.state["messages"] is not snapshot["messages"]:
        stamp = None
    # Tool loops checkpoint as running before asking for the next response.
    # The next streaming save can append to exactly that same timeline.
    if type(messages) is ChatMessages and (
        status == "streaming"
        or (status == "running" and type(store) is SQLiteCheckpointStore)
    ):
        return tracker_from_commit(committed, store, stream=messages, stamp=stamp)
    return tracker_from_commit(committed, store)


def _native_messages(messages):
    return (
        type(messages) is ChatMessages
        and type(messages._owned_items) is list
        and getattr(messages._to_state, "__func__", None)
        is ChatMessages._snapshot_implementation
        and getattr(messages._state_with_items, "__func__", None)
        is ChatMessages._state_builder
        and messages._safe_copy is ChatMessages._safe_copy_implementation
        and is_plain_json(messages.metadata)
    )


def _native_snapshot(messages, build):
    """Only native serializers can guarantee a private timeline snapshot."""
    return (
        _native_messages(messages)
        and getattr(build, "__func__", None)
        is AgentConversationMixin._checkpoint_builder
    )


class _StreamSnapshot(msgspec.Struct):
    """One local handoff from an async SQLite save to its stream finalizer."""

    items: list | None = None
    saved: tuple[int, Any] | None = None
    borrowed: bool = False
    copied_saved: tuple[int, Any] | None = None
    stream_window: tuple[IDWindow, StreamFormat] | None = None

    def record(self, store, tracker, saved):
        self.saved = saved if _matches_saved(tracker, saved) else None
        self.stream_window = (
            store._committed_stream_window(tracker.base, tracker.digest)
            if self.saved is not None
            else None
        )

    def take(self, messages, saved):
        self.borrowed = False
        self.copied_saved = None
        items, self.items = self.items, None
        expected, self.saved = self.saved, None
        if (
            items is not None
            and saved is not None
            and saved is expected
            and messages._prefix.saved is saved
            and messages._prefix.exclusive
            and len(items) == len(messages) == saved[0]
        ):
            # Native tree copies preserve immutable string identities.
            if messages._prefix.tree_size == len(items):
                self.copied_saved = saved
            # Receipts and thread metadata may have changed during the await.
            return messages._state_with_items(items)
        if saved is not None and saved is expected and items is None:
            with messages._runtime_lock:
                if (
                    messages._stream_owner is None
                    and messages._stream_baseline is None
                    and messages._prefix.exclusive
                    and messages._prefix.saved is saved
                    and len(messages) == saved[0]
                ):
                    # Without a detached snapshot (append or shared prefix), own
                    # the list now and detach its contents on mutable access.
                    baseline = messages._state_with_items(messages._owned_items.copy())
                    self.borrowed = True
                    messages._stream_baseline = baseline
                    return baseline
        return messages._to_state()


def _matches_saved(tracker, saved):
    return (
        saved is not None
        and saved[0] == tracker.count
        and saved[1].hexdigest() == tracker.digest
    )


def _record_stream_append(messages, store, tracker, snapshot):
    owner = messages._prefix
    saved = owner.saved
    if snapshot is not None:
        snapshot.record(store, tracker, saved)
    if not owner.stream_count or not _matches_saved(tracker, saved):
        return
    # A planned digest alone does not prove the append passed the store's
    # duplicate-ID check. Require the exact receipt from the native writer.
    if store._committed_history_digest(tracker.base) == tracker.digest:
        owner.stream_verified = saved


def _publish_stream(
    messages,
    settled,
    snapshot,
    owner,
    *,
    borrowed=False,
    copied_saved=None,
):
    """Check for competing edits, then publish an independent timeline."""
    native = owner is not None and _native_messages(messages)
    unchanged_copy = False
    if native and messages._prefix.exclusive:
        # The comparison does not retain the borrowed list. Metadata and
        # context anchors still go through the normal snapshot builder.
        items = messages._owned_items
        # A private edit invalidates the saved token. Appends preserve it
        # but change the length. Keep comparing all control fields either way.
        unchanged_copy = (
            copied_saved is not None
            and messages._prefix.saved is copied_saved
            and len(items) == copied_saved[0]
        )
        if unchanged_copy:
            items = snapshot["items"]
        current = messages._state_with_items(items)
    else:
        current = messages._to_state()
    if current != snapshot:
        raise RuntimeError(
            "ChatMessages changed while its Agent stream was active; "
            "the completed stream was checkpointed but was not allowed "
            "to overwrite the newer in-memory history."
        )

    if (
        native
        and getattr(messages._hydrate_state, "__func__", None)
        is ChatMessages._hydrate_implementation
        and owner.stream_count
        and _native_messages(settled)
        and settled._prefix is owner
        and len(settled) >= owner.stream_count
    ):
        # The snapshot is no longer needed for conflict detection.
        # Hooks can retain settled, so never lend its new mutable items.
        edits, closed = owner.edits, owner.tools_closed_through
        suffix = copy_history_tree(settled._owned_items[owner.stream_count :])
        if suffix is not None:
            source = messages._prefix
            # Equality alone cannot prove identity for the text size table.
            reuse_chatml = (
                (borrowed or unchanged_copy)
                and source.exclusive
                and source.chatml_through == owner.stream_count == len(messages)
                and not any(
                    type(item) is not dict or ChatMessages._native_compaction(item)
                    for item in suffix
                )
            )
            items = snapshot.pop("items")
            items.extend(suffix)
            # A steering continuation immediately checkpoints this timeline.
            # Hydration assigns missing legacy IDs, so only carry a complete
            # digest when all new occurrences already have stable IDs.
            saved = owner.saved
            carry = (
                saved is not None
                and saved[0] == len(items)
                and all(
                    type(item) is dict
                    and type(item.get("item_id")) is str
                    and item["item_id"]
                    for item in suffix
                )
            )
            messages._hydrate_state(
                settled._state_with_items(items),
                take_ownership=True,
                _verified_ids=carry and saved is owner.stream_verified,
            )
            if borrowed:
                # A retained finalizer or an older hook can still own this prefix.
                messages._shared_count = owner.stream_count
            # Native ID repair leaves call_id, id and type untouched.
            # Never advance beyond the boundary captured before the copy.
            if (
                closed
                and owner.exclusive
                and owner.edits == edits
                and messages._prefix.exclusive
                and getattr(messages._restore_item_ids, "__func__", None)
                is ChatMessages._native_restore_ids
            ):
                messages._prefix.tools_closed_through = closed
            if reuse_chatml and source.exclusive and messages._prefix.exclusive:
                # Only the original prefix is proven. Validate new records on
                # demand and never share a table with a retained finalizer.
                target = messages._prefix
                target.chatml_through = source.chatml_through
                target.plain_end = source.plain_end
                target.sized_upload = source.sized_upload
                target.size_cache = source.size_cache
                target.upload = source.upload
                source.drop_sizes()
            if carry:
                messages._prefix.saved = saved
            return
    messages._replace_from(settled)


class AgentConversationMixin:
    """Conversation state, inbox, checkpoint, and durable-resume behavior."""

    @staticmethod
    def _validated_checkpoint_messages(state: Mapping[str, Any]) -> Mapping[str, Any]:
        """Normalize borrowed mappings before defensive hydration."""
        normalized = _checkpoint_message_state(state)
        normalized["items"] = [dict(item) for item in normalized["items"]]
        return normalized

    def _messages_for_restore(self, state, *, owned: bool):
        if owned:
            return _checkpoint_message_state(state)
        return self._validated_checkpoint_messages(state)

    def get_model_configuration(
        self, *, scope: ExecutionScope | None = None
    ) -> ModelConfiguration | None:
        """Recover the last audited request and conversation reasoning settings.

        This reads checkpoint state without constructing or modifying a model.
        It does not represent an unexecuted selection or a pending inbox update.
        """
        if scope is not None and not isinstance(scope, ExecutionScope):
            raise TypeError("`scope` must be ExecutionScope or None")
        return last_model_configuration(self._reasoning_checkpoint_state(scope))

    def get_last_model_metadata(
        self, *, scope: ExecutionScope | None = None
    ) -> dict[str, str] | None:
        """Return the identity of the last model recorded for a checkpointed thread."""
        if scope is not None and not isinstance(scope, ExecutionScope):
            raise TypeError("`scope` must be ExecutionScope or None")
        return last_model_metadata(self._reasoning_checkpoint_state(scope))

    def get_reasoning_effort(
        self,
        messages: ChatMessages | List[Mapping[str, Any]] | None = None,
        *,
        scope: ExecutionScope | None = None,
        model_preference: str | None = None,
    ) -> str | None:
        """Return the effort active for a conversation or checkpointed thread.

        A persisted conversation update takes precedence over the model's
        constructor setting. Pending inbox updates take effect when drained.
        """
        if messages is not None and not isinstance(messages, (ChatMessages, list)):
            raise TypeError("`messages` must be ChatMessages, a list, or None")
        if scope is not None and not isinstance(scope, ExecutionScope):
            raise TypeError("`scope` must be ExecutionScope or None")

        if messages is None:
            state = self._reasoning_checkpoint_state(scope)
            if state is not None:
                messages = state.get("messages", {}).get("items", [])
                if model_preference is None:
                    saved_preference = state.get("model_preference")
                    if isinstance(saved_preference, str):
                        model_preference = saved_preference

        model = self._reasoning_model(model_preference)
        supports = getattr(model, "supports_reasoning_effort", None)
        if callable(supports) and not supports():
            return None

        updated = reasoning_effort_from_history(messages)
        if updated is not None:
            return updated
        params = getattr(model, "sampling_run_params", None)
        return params.get("reasoning_effort") if isinstance(params, Mapping) else None

    def _reasoning_model(self, model_preference: str | None):
        model = self.model
        if not isinstance(model, ModelGateway):
            return model
        if model_preference is None:
            return model.models[0]
        model.validate_model_name(model_preference)
        return model.models[model._model_name_to_index[model_preference]]

    def _reasoning_checkpoint_state(
        self, scope: ExecutionScope | None
    ) -> Mapping[str, Any] | None:
        context = get_execution_context()
        inbox = getattr(self, "agent_inbox", None)
        thread_id = (
            scope.thread_id
            if scope is not None
            else context.get("thread_id")
            or (inbox.thread_id if inbox is not None and inbox._scope_bound else None)
        )
        store = self._get_effective_checkpoint_store(thread_id)
        if store is None or thread_id is None:
            return None
        namespace = self.get_module_name()
        run_id = scope.run_id if scope is not None else context.get("run_id")
        return _select_checkpoint_state(
            store,
            namespace,
            thread_id,
            run_id if isinstance(run_id, str) else None,
            _get_history_origin(),
            allow_latest=scope is None or scope.run_id is None,
        )

    def _coerce_chat_messages(
        self,
        messages: Optional[Union[ChatMessages, List[Mapping[str, Any]]]] = None,
    ) -> ChatMessages:
        if messages is None:
            return ChatMessages()
        if isinstance(messages, ChatMessages):
            return messages
        if isinstance(messages, list):
            return ChatMessages(messages)
        raise TypeError(
            "`messages` must be a `ChatMessages`, a list of mappings or None, "
            f"given `{type(messages)}`"
        )

    # --- Execution Context Resolution ---

    def _get_effective_checkpoint_store(self, thread_id=None):
        checkpoint_store = getattr(self, "checkpoint_store", None)
        if checkpoint_store is not None:
            return checkpoint_store
        context = get_execution_context()
        inherited = context.get("checkpoint_store")
        if inherited is not None:
            return inherited
        thread_id = thread_id or context.get("thread_id")
        if self.agent_dir is not None and thread_id is not None:
            if self._resources.has_thread(thread_id):
                return self._bind_resources(thread_id).checkpoint_store
        return None

    def _get_effective_task_store(self):
        return get_execution_context().get("task_store")

    def _get_effective_agent_inbox(self):
        inherited = get_execution_context().get("agent_inbox")
        if inherited is not None:
            return inherited
        return getattr(self, "agent_inbox", None)

    def _get_scoped_agent_inbox(self, scope: ExecutionScope):
        inherited = get_execution_context().get("agent_inbox")
        namespace = self.get_module_name()
        if inherited is not None:
            return inherited.fork(
                owner=namespace,
                namespace=namespace,
                thread_id=scope.thread_id,
                run_id=scope.run_id,
            )
        inbox = getattr(self, "agent_inbox", None)
        if inbox is None:
            return None
        inbox.bind_scope(scope, namespace=namespace)
        return inbox.fork(
            owner=namespace,
            namespace=namespace,
            thread_id=scope.thread_id,
            run_id=scope.run_id,
        )

    def set_agent_inbox(self, agent_inbox: AgentInbox) -> None:
        self.agent_inbox = agent_inbox
        self.tool_library.set_agent_inbox(agent_inbox)

    def _raise_if_background_task_interrupted(self) -> None:
        task_handle = get_execution_context().get("task_handle")
        if task_handle is None:
            return
        if task_handle.is_interrupt_requested():
            if self.config.get("verbose", False):
                cprint(
                    f"[{self.name}][task_interrupt] task_id={task_handle.task_id}",
                    bc="b",
                    ls="b",
                )
            raise TaskInterruptRequestedError(task_handle.task_id)

    def _handle_control_notifications(
        self,
        notifications: List[AgentNotification],
    ) -> List[AgentNotification]:
        remaining = []
        for notification in notifications:
            if notification.source != "control":
                remaining.append(notification)
                continue

            command = (notification.status or "").lower()
            reason = notification.metadata.get("reason")
            task_handle = get_execution_context().get("task_handle")
            task_id = getattr(task_handle, "task_id", None)

            if command == "interrupt":
                raise TaskInterruptRequestedError(
                    task_id or get_execution_context().get("run_id") or "unknown",
                    str(reason) if reason else None,
                )
            if command == "pause":
                raise TaskPauseRequestedError(
                    task_id if isinstance(task_id, str) else None,
                    str(reason) if reason else None,
                )

            remaining.append(notification)
        return remaining

    @staticmethod
    def _inbox_receipt_ids(messages) -> set[str]:
        if isinstance(messages, ChatMessages):
            return set(messages.metadata.get("inbox_receipts", ()))
        return {
            receipt
            for item in messages
            for receipt in item.get("metadata", {}).get("inbox_receipts", ())
        }

    def _record_inbox_receipts(self, messages, ids) -> None:
        if isinstance(messages, ChatMessages):
            messages.metadata["inbox_receipts"] = sorted(
                self._inbox_receipt_ids(messages).union(ids)
            )

    def _stage_checkpoint_history(self, messages):
        if (
            isinstance(messages, ChatMessages)
            and self._get_effective_checkpoint_store() is not None
        ):
            return messages.copy()
        return messages

    @staticmethod
    def _publish_checkpoint_history(original, staged) -> None:
        if (
            isinstance(original, ChatMessages)
            and isinstance(staged, ChatMessages)
            and original is not staged
        ):
            original._replace_from(staged)

    @staticmethod
    def _emit_notification_drain(notification_ids) -> None:
        ids = sorted(set(notification_ids))
        if ids:
            emit_event(
                EventType.NOTIFICATION_DRAIN,
                {"count": len(ids), "notification_ids": ids},
            )

    @staticmethod
    def _forward_task_messages(inbox: AgentInbox) -> None:
        task_handle = get_execution_context().get("task_handle")
        if task_handle is not None:
            task_handle.forward_messages(inbox)

    @staticmethod
    def _ack_task_messages(notification_ids) -> None:
        task_handle = get_execution_context().get("task_handle")
        if task_handle is not None:
            task_handle.ack_messages(list(notification_ids))

    def _prepare_inbox_delivery(self, inbox, messages, notifications, *, drain):
        if not drain:
            return self._handle_control_notifications(notifications)
        known = self._inbox_receipt_ids(messages)
        inbox.mark_delivered(
            item.notification_id
            for item in notifications
            if item.notification_id in known
        )
        pending = [item for item in notifications if item.notification_id not in known]
        try:
            return self._handle_control_notifications(pending)
        except (TaskInterruptRequestedError, TaskPauseRequestedError) as error:
            command = (
                "interrupt"
                if isinstance(error, TaskInterruptRequestedError)
                else "pause"
            )
            consumed = next(
                (
                    item.notification_id
                    for item in pending
                    if item.source == "control" and item.status == command
                ),
                None,
            )
            if consumed is not None:
                if self._get_effective_checkpoint_store() is None:
                    self._record_inbox_receipts(messages, [consumed])
                inbox.mark_delivered([consumed])
            self._release_inbox_notifications(error, except_ids=inbox.delivered_ids())
            if self._get_effective_checkpoint_store() is None:
                inbox.ack(inbox.delivered_ids())
            raise
        except BaseException as error:
            self._release_inbox_notifications(error)
            raise

    def _finish_inbox_delivery(self, inbox, messages, notifications, *, drain):
        ids = [item.notification_id for item in notifications]
        configuration = [
            item
            for item in notifications
            if item.source == "model_configuration"
            and item.status == "reasoning_effort"
        ]
        if configuration:
            effort = configuration[-1].metadata["reasoning_effort"]
            update = {
                "type": "model_configuration",
                "reasoning_effort": effort,
                "metadata": {
                    "inbox_receipts": [item.notification_id for item in configuration]
                },
            }
            if isinstance(messages, ChatMessages):
                active_turn = messages.get_active_turn()
                start = (
                    active_turn.get("start_item_index")
                    if active_turn is not None
                    else None
                )
                has_model_output = isinstance(start, int) and any(
                    item.get("role") == "assistant"
                    or item.get("type")
                    in {"reasoning", "function_call", "tool_search_call"}
                    for item in messages[start:]
                )
                if has_model_output:
                    messages.append(update)
                else:
                    messages.insert_before_active_turn(update)
            else:
                messages.append(update)
        notification_messages = inbox.render_messages(
            item for item in notifications if item not in configuration
        )
        for item in notification_messages:
            item["metadata"] = {**item.get("metadata", {}), "inbox_receipts": ids}
        self._persist_notification_messages(messages, notification_messages)
        if drain:
            self._record_inbox_receipts(messages, ids)
            inbox.mark_delivered(ids)
            inbox.release(except_ids=inbox.delivered_ids())
            if self._get_effective_checkpoint_store() is None:
                delivered_ids = inbox.delivered_ids()
                inbox.ack(delivered_ids)
                self._ack_task_messages(delivered_ids)
                self._emit_notification_drain(delivered_ids)
        return bool(notification_messages)

    def _drain_inbox_into_messages(
        self,
        messages: Union[ChatMessages, List[Mapping[str, Any]]],
        *,
        vars: Optional[Mapping[str, Any]] = None,
        scope: Optional[ExecutionScope] = None,
        drain_notifications: bool = True,
    ) -> bool:
        inbox = self._get_effective_agent_inbox()
        if inbox is None:
            return False

        self._forward_task_messages(inbox)

        notifications = inbox.claim() if drain_notifications else inbox.peek()
        notifications = self._prepare_inbox_delivery(
            inbox, messages, notifications, drain=drain_notifications
        )
        if not notifications:
            self._finish_inbox_delivery(inbox, messages, [], drain=drain_notifications)
            return False

        try:
            notification_context = self._run_lifecycle_hooks(
                "transform_notifications",
                NotificationContext(
                    scope=scope or get_execution_context()["scope"],
                    vars=vars or {},
                    notifications=tuple(notifications),
                    messages=messages,
                ),
            )
            notification_context = _require_lifecycle_payload(
                "transform_notifications", notification_context, NotificationContext
            )
            notifications = list(notification_context.notifications)
            if not all(isinstance(item, AgentNotification) for item in notifications):
                raise TypeError(
                    "NotificationContext.notifications must contain AgentNotification"
                )
            return self._finish_inbox_delivery(
                inbox, messages, notifications, drain=drain_notifications
            )
        except BaseException as error:
            if drain_notifications:
                self._release_inbox_notifications(error)
            raise

    async def _adrain_inbox_into_messages(
        self,
        messages: Union[ChatMessages, List[Mapping[str, Any]]],
        *,
        vars: Optional[Mapping[str, Any]] = None,
        scope: Optional[ExecutionScope] = None,
        drain_notifications: bool = True,
    ) -> bool:
        inbox = self._get_effective_agent_inbox()
        if inbox is None:
            return False

        self._forward_task_messages(inbox)

        notifications = inbox.claim() if drain_notifications else inbox.peek()
        notifications = self._prepare_inbox_delivery(
            inbox, messages, notifications, drain=drain_notifications
        )
        if not notifications:
            self._finish_inbox_delivery(inbox, messages, [], drain=drain_notifications)
            return False

        try:
            notification_context = await self._arun_lifecycle_hooks(
                "transform_notifications",
                NotificationContext(
                    scope=scope or get_execution_context()["scope"],
                    vars=vars or {},
                    notifications=tuple(notifications),
                    messages=messages,
                ),
            )
            notification_context = _require_lifecycle_payload(
                "transform_notifications", notification_context, NotificationContext
            )
            notifications = list(notification_context.notifications)
            if not all(isinstance(item, AgentNotification) for item in notifications):
                raise TypeError(
                    "NotificationContext.notifications must contain AgentNotification"
                )
            return self._finish_inbox_delivery(
                inbox, messages, notifications, drain=drain_notifications
            )
        except BaseException as error:
            if drain_notifications:
                self._release_inbox_notifications(error)
            raise

    # --- Inbox Delivery ---

    def _build_model_messages(
        self,
        messages: Union[ChatMessages, List[Mapping[str, Any]]],
        *,
        vars: Optional[Mapping[str, Any]] = None,
        scope: Optional[ExecutionScope] = None,
        drain_notifications: bool = True,
    ) -> Union[ChatMessages, List[Mapping[str, Any]]]:
        if isinstance(messages, ChatMessages):
            working_messages: Union[ChatMessages, List[Mapping[str, Any]]] = (
                messages if drain_notifications else messages.copy()
            )
        else:
            working_messages = messages if drain_notifications else list(messages)

        self._drain_inbox_into_messages(
            working_messages,
            vars=vars,
            scope=scope,
            drain_notifications=drain_notifications,
        )
        return self._project_task_context(working_messages)

    async def _abuild_model_messages(
        self,
        messages: Union[ChatMessages, List[Mapping[str, Any]]],
        *,
        vars: Optional[Mapping[str, Any]] = None,
        scope: Optional[ExecutionScope] = None,
        drain_notifications: bool = True,
    ) -> Union[ChatMessages, List[Mapping[str, Any]]]:
        if isinstance(messages, ChatMessages):
            working_messages: Union[ChatMessages, List[Mapping[str, Any]]] = (
                messages if drain_notifications else messages.copy()
            )
        else:
            working_messages = messages if drain_notifications else list(messages)

        await self._adrain_inbox_into_messages(
            working_messages,
            vars=vars,
            scope=scope,
            drain_notifications=drain_notifications,
        )
        return self._project_task_context(working_messages)

    def _project_task_context(
        self,
        messages: Union[ChatMessages, List[Mapping[str, Any]]],
    ) -> Union[ChatMessages, List[Mapping[str, Any]]]:
        """Render stored task context only in the model-facing projection."""
        items = _history_for_read(messages)
        has_context = any(
            isinstance(item.get("metadata"), Mapping)
            and item["metadata"].get("task_context")
            for item in items
        )
        if not has_context:
            return messages

        projected = (
            messages.copy()
            if isinstance(messages, ChatMessages)
            else [deepcopy(dict(item)) for item in messages]
        )
        for item in projected:
            metadata = item.get("metadata")
            if not isinstance(metadata, Mapping):
                continue
            task_context = metadata.get("task_context")
            if not task_context:
                continue
            projected_metadata = dict(metadata)
            projected_metadata.pop("task_context", None)
            if projected_metadata:
                item["metadata"] = projected_metadata
            else:
                item.pop("metadata", None)
            prefix = apply_xml_tags("context", str(task_context)) + "\n\n"
            content = item.get("content")
            if isinstance(content, str):
                item["content"] = prefix + content
                continue
            if isinstance(content, list):
                text_parts = [
                    part
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                if text_parts:
                    text_parts[-1]["text"] = prefix + str(
                        text_parts[-1].get("text", "")
                    )
                else:
                    content.append({"type": "text", "text": prefix.rstrip()})
        return projected

    def _persist_notification_message(
        self,
        messages: Union[ChatMessages, List[Mapping[str, Any]]],
        notification_message: Optional[Mapping[str, Any]],
    ) -> None:
        if notification_message is None:
            return
        if isinstance(messages, ChatMessages):
            is_conversation_content = "inbox_origin" in notification_message.get(
                "metadata", {}
            ) or isinstance(notification_message.get("content"), list)
            if messages.get_active_turn_size() <= 2 and not is_conversation_content:
                messages.insert_before_active_turn(notification_message)
            else:
                messages.append(notification_message)
            return
        messages.append(notification_message)

    def _persist_notification_messages(
        self,
        messages: Union[ChatMessages, List[Mapping[str, Any]]],
        notification_messages: List[Mapping[str, Any]],
    ) -> None:
        for notification_message in notification_messages:
            self._persist_notification_message(messages, notification_message)

    # --- Thread And Run Resolution ---

    def _prepare_messages_scope(
        self,
        *,
        messages: Optional[Union[ChatMessages, List[Mapping[str, Any]]]],
        scope: Optional[ExecutionScope],
    ) -> Tuple[
        Optional[Union[ChatMessages, List[Mapping[str, Any]]]],
        ExecutionScope,
        str,
        str,
    ]:
        effective_checkpoint_store = self._get_effective_checkpoint_store()
        should_use_chat_messages = (
            effective_checkpoint_store is not None
            or isinstance(messages, ChatMessages)
            or scope is not None
            or self.tool_library.has_deferred_tools
        )
        if should_use_chat_messages:
            messages = self._coerce_chat_messages(messages)

        effective_thread_id = self._resolve_thread_id(
            messages=messages,
            thread_id=scope.thread_id if scope is not None else None,
        )
        effective_run_id = self._resolve_run_id(
            messages=messages,
            run_id=scope.run_id if scope is not None else None,
        )
        effective_scope = (scope or get_execution_context()["scope"]).with_overrides(
            thread_id=effective_thread_id,
            namespace=self.get_module_name(),
            run_id=effective_run_id,
        )
        return messages, effective_scope, effective_thread_id, effective_run_id

    def _resolve_thread_id(
        self,
        *,
        messages: Optional[Union[ChatMessages, List[Mapping[str, Any]]]],
        thread_id: Optional[str],
    ) -> str:
        if isinstance(thread_id, str) and thread_id:
            return thread_id
        if isinstance(messages, ChatMessages) and messages.thread_id:
            return messages.thread_id
        inherited = get_execution_context().get("thread_id")
        if isinstance(inherited, str) and inherited:
            return inherited
        return new_thread_id()

    def _resolve_run_id(
        self,
        *,
        messages: Optional[Union[ChatMessages, List[Mapping[str, Any]]]],
        run_id: Optional[str],
    ) -> str:
        if isinstance(run_id, str) and run_id:
            return run_id
        if isinstance(messages, ChatMessages):
            active_turn = messages.get_active_turn()
            if active_turn and isinstance(active_turn.get("turn_id"), str):
                return active_turn["turn_id"]
        inherited = get_execution_context().get("run_id")
        if isinstance(inherited, str) and inherited:
            return inherited
        return new_run_id()

    # --- Chat Turn Tracking ---

    def _start_chat_turn_if_needed(
        self,
        *,
        messages: ChatMessages,
        turn_id: str,
    ) -> None:
        messages._ensure_stream_available()
        active_turn = messages.get_active_turn()
        if active_turn is not None:
            if active_turn.get("turn_id") == turn_id:
                return
            messages.end_turn(event="interrupt")

        messages.begin_turn(
            namespace=self.get_module_name(),
            turn_id=turn_id,
        )

    def _append_response_to_chat_messages(  # noqa: C901
        self,
        messages: Union[ChatMessages, List[Mapping[str, Any]]],
        raw_response: Union[str, Mapping[str, Any], ModelStreamResponse],
        response_type: str,
        metadata: Optional[Mapping[str, Any]],  # noqa: ARG002
        *,
        reasoning: str | None = None,
        history_items: Optional[List[Mapping[str, Any]]] = None,
    ) -> None:
        if not isinstance(messages, ChatMessages):
            return
        if isinstance(raw_response, ModelStreamResponse):
            return
        if response_type != "text_generation" and "structured" not in response_type:
            return

        if history_items:
            if any(item.get("type") == "reasoning" for item in history_items):
                reasoning = None
            elif reasoning:
                messages.add_reasoning(reasoning, role="assistant")
                reasoning = None
            messages.extend(history_items)
            if any(
                item.get("type") == "message" and item.get("role") == "assistant"
                for item in history_items
            ):
                return

        answer = None
        reasoning_content = reasoning
        if isinstance(raw_response, str):
            answer = raw_response
        elif isinstance(raw_response, Mapping):
            answer = raw_response.get("answer")
            if answer is None and "answer" not in raw_response:
                answer = raw_response.get("text")
            if answer is None and "structured" in response_type:
                answer = msgspec_dumps(raw_response)
            else:
                reasoning_content = (
                    self._extract_reasoning_content(raw_response) or reasoning_content
                )
        elif raw_response is not None:
            answer = str(raw_response)

        if reasoning_content is not None or answer is not None:
            messages.add_assistant_response(
                content=answer,
                reasoning_content=reasoning_content,
            )

    # --- Response Extraction Helpers ---

    def _append_failed_tool_stream_history(self, messages, model_response) -> None:
        if not isinstance(messages, ChatMessages):
            return
        start = len(messages)
        # Keep received diagnostics without turning incomplete calls into intents.
        messages.extend(
            item
            for item in model_response.chat_accumulator.snapshot()
            if item.get("type") == "reasoning"
            or (item.get("type") == "message" and item.get("role") == "assistant")
        )
        attach_response_metadata(messages, model_response.metadata, after_index=start)

    def _append_tool_model_history(
        self,
        messages: Union[ChatMessages, List[Mapping[str, Any]]],
        model_response: Union[ModelResponse, ModelStreamResponse],
    ) -> set[str]:
        uses_canonical_history = isinstance(
            messages, ChatMessages
        ) or self._model_uses_canonical_history(messages)
        if not uses_canonical_history:
            return set()
        if isinstance(model_response, ModelStreamResponse):
            items = model_response.chat_accumulator.snapshot(
                fallback_reasoning=model_response.reasoning
            )
        else:
            items = getattr(model_response, "history_items", [])
        if not isinstance(items, list):
            return set()
        has_commentary = bool(getattr(model_response, "commentary", None))
        call_item_types = {"function_call", *native_item_types()}
        trajectory_items = [
            item
            for item in items
            if (
                item.get("type")
                in {
                    "reasoning",
                    "tool_search_call",
                    "tool_search_output",
                    *call_item_types,
                }
                or (
                    has_commentary
                    and item.get("type") == "message"
                    and item.get("role") == "assistant"
                    and (
                        item.get("phase") == "commentary"
                        or item.get("visibility") == "commentary"
                    )
                )
            )
        ]
        messages.extend(trajectory_items)

        existing_call_ids = set(_pending_tool_calls(messages))
        get_tool_intents = getattr(model_response, "get_tool_intents", None)
        if callable(get_tool_intents):
            missing_calls = []
            for intent in get_tool_intents():
                if intent.id in existing_call_ids:
                    continue
                arguments = intent.arguments
                if isinstance(arguments, str):
                    serialized_arguments = arguments
                else:
                    serialized_arguments = msgspec.json.encode(
                        arguments if arguments is not None else {}
                    ).decode()
                missing_calls.append(
                    {
                        "type": "function_call",
                        "call_id": intent.id,
                        "name": intent.name,
                        "arguments": serialized_arguments,
                    }
                )
                existing_call_ids.add(intent.id)
            messages.extend(missing_calls)
            trajectory_items.extend(missing_calls)

        return {item["type"] for item in trajectory_items}

    def _extend_tool_response_history(
        self,
        messages: Union[ChatMessages, List[Mapping[str, Any]]],
        tool_response_messages: List[Mapping[str, Any]],
    ) -> None:
        uses_canonical_history = isinstance(
            messages, ChatMessages
        ) or self._model_uses_canonical_history(messages)
        if not uses_canonical_history:
            messages.extend(tool_response_messages)
            return

        call_item_types = {"function_call", *native_item_types()}
        open_call_ids = set(_pending_tool_calls(messages))
        normalized = ChatMessages(tool_response_messages).to_items()
        messages.extend(
            item
            for item in normalized
            if not (
                item.get("type") in call_item_types
                and (item.get("call_id") or item.get("id")) in open_call_ids
            )
        )

    def _model_uses_canonical_history(self, messages) -> bool:
        if not isinstance(messages, list):
            return False
        try:
            model = self.model
        except AttributeError:
            return False
        return bool(getattr(model, "_uses_canonical_history", False))

    def _extract_reasoning_content(
        self,
        payload: Mapping[str, Any],
    ) -> Optional[str]:
        for field in ("reasoning_content", "reasoning_text", "think", "reasoning"):
            value = payload.get(field)
            if isinstance(value, str) and value:
                return value
        return None

    def _finalize_chat_turn(
        self,
        messages: Union[ChatMessages, List[Mapping[str, Any]]],
        raw_response: Union[str, Mapping[str, Any], ModelStreamResponse],
    ) -> Union[ChatMessages, List[Mapping[str, Any]]]:
        if not isinstance(messages, ChatMessages):
            return messages

        if isinstance(raw_response, ModelStreamResponse):
            return messages

        finalized = self._stage_checkpoint_history(messages)
        finalized.end_turn(event="complete")
        return finalized

    def _stream_snapshot_options(self, messages):
        # Do not pass private handoff state through custom save/finalizer hooks.
        if (
            type(messages) is ChatMessages
            and messages._prefix.exclusive
            and getattr(self._acheckpoint_save, "__func__", None)
            is AgentConversationMixin._stream_save
            and getattr(self._acommit_checkpoint_state, "__func__", None)
            is AgentConversationMixin._stream_commit
            and getattr(self._prepare_checkpoint_write, "__func__", None)
            is AgentConversationMixin._checkpoint_planner
            and getattr(self._aprepare_checkpoint_write, "__func__", None)
            is AgentConversationMixin._acommit_checkpoint_prepare
            and getattr(self._build_checkpoint_state, "__func__", None)
            is AgentConversationMixin._checkpoint_builder
            and getattr(self._attach_stream_checkpoint_finalizer, "__func__", None)
            is AgentConversationMixin._stream_attach
        ):
            return {"_stream_snapshot": _StreamSnapshot()}
        return {}

    def _attach_stream_checkpoint_finalizer(  # noqa: C901
        self,
        model_response: ModelStreamResponse,
        messages: Union[ChatMessages, List[Mapping[str, Any]]],
        vars: Mapping[str, Any],
        *,
        async_mode: bool = False,
        model_preference: str | None = None,
        tool_filter=None,
        _stream_snapshot: _StreamSnapshot | None = None,
    ) -> None:
        # Producers can finish on a worker thread after Agent.forward has returned.
        # Capture the execution identity while it is still bound.
        context = contextvars.copy_context()
        scope = get_execution_context().get("scope")
        tracked = isinstance(messages, ChatMessages)
        saved = (
            messages._prefix.saved if tracked and _native_messages(messages) else None
        )
        source_state = None
        if tracked:
            source_state = (
                _stream_snapshot.take(messages, saved)
                if _stream_snapshot is not None
                else messages._to_state()
            )
        borrowed = _stream_snapshot is not None and _stream_snapshot.borrowed
        copied_saved = (
            _stream_snapshot.copied_saved if _stream_snapshot is not None else None
        )
        try:
            if borrowed and _stream_snapshot.stream_window is not None:
                stream_messages = messages._copy_for_stream(
                    stream_window=(saved, *_stream_snapshot.stream_window)
                )
            else:
                stream_messages = (
                    messages._copy_for_stream() if tracked else deepcopy(messages)
                )
            owner = None
            run_id = None
            if tracked:
                if (
                    saved is not None
                    and messages._prefix.saved is saved
                    and type(stream_messages) is ChatMessages
                    and stream_messages._prefix.saved is saved
                    and saved[0] == len(source_state["items"])
                ):
                    owner = stream_messages._prefix
                    owner.stream_count = saved[0]
                active_turn = messages.get_active_turn()
                if active_turn is None or not isinstance(
                    active_turn.get("turn_id"), str
                ):
                    raise RuntimeError(
                        "Cannot attach a stream without an active Agent turn"
                    )
                run_id = active_turn["turn_id"]
                messages._claim_stream(run_id)
        except BaseException:
            if borrowed:
                with messages._runtime_lock:
                    if messages._stream_baseline is source_state:
                        messages._stream_baseline = None
            raise

        def append_stream_history(final_state):
            start = len(stream_messages)
            stream_messages.extend(final_state.items)
            attach_response_metadata(
                stream_messages, final_state.metadata, after_index=start
            )

        def prepare(final_state):
            output = final_state.output
            if (
                final_state.status == "completed"
                and final_state.response_type == "text_generation"
            ):
                output = self._compose_truncated_response(output)
            return self._run_end_context(
                outcome=final_state.status,
                messages=stream_messages,
                vars=vars,
                scope=scope,
                output=output,
                error=final_state.error,
            )

        def close_turn(settled, status, error):
            if not isinstance(settled, ChatMessages):
                return
            if status == "interrupted":
                self._close_interrupted_tool_calls(
                    settled, reason=str(error) if error is not None else None
                )
            elif settled.get_active_turn() is not None:
                settled.end_turn(
                    event={"completed": "complete", "paused": "pause"}.get(
                        status, "fail"
                    )
                )

        released = False

        def release(settled, committed):
            nonlocal released
            if released:
                return
            released = True
            if not tracked:
                if committed:
                    messages[:] = settled
                return
            try:
                if committed:
                    # Serialize publication with the first mutable access,
                    # even when a reader has already detached the snapshot.
                    with messages._runtime_lock if borrowed else nullcontext():
                        if borrowed:
                            messages._stream_baseline = None
                        _publish_stream(
                            messages,
                            settled,
                            source_state,
                            owner,
                            borrowed=borrowed,
                            copied_saved=copied_saved,
                        )
            finally:
                if owner is not None:
                    owner.stream_count = 0
                    owner.stream_verified = None
                messages._release_stream(run_id)

        def finalize_stream(final_state):
            settled = stream_messages
            committed = False
            try:
                append_stream_history(final_state)
                try:
                    forced = final_state.status != "completed"
                    retry = self._schedule_truncated_response_retry(
                        settled,
                        final_state.response_type,
                        final_state.output,
                        final_state.metadata,
                        forced=forced,
                    )
                    if retry:
                        self._checkpoint_save(settled, vars)
                        complete = False
                    else:
                        run_end = prepare(final_state)
                        complete = self._ready_to_complete(settled, vars, force=forced)
                    if complete:
                        run_end = self._run_run_end_hook("before_run_end", run_end)
                except (Exception, asyncio.CancelledError) as error:
                    outcome = self._terminal_error_outcome(error)
                    _seal_terminal_steering(self, settled, error)
                    close_turn(settled, outcome, error)
                    self._checkpoint_save(settled, vars, status=outcome)
                    committed = True
                    raise
                if not complete:
                    if not retry:
                        model_response._settled_output = run_end.output
                    # Publish the durable intermediate history and release this
                    # provider stream's claim before a successor can claim it.
                    release(settled, True)
                    prefix = self._truncated_response_prefix() if retry else None
                    result = self._execute_prepared_run(
                        None,
                        {
                            "messages": messages,
                            "vars": vars,
                            "scope": scope,
                            "model_preference": model_preference,
                            "tool_filter": tool_filter,
                        },
                        continuation=True,
                    )
                    model_response._set_continuation(
                        self._steering_stream_result(result),
                        output_prefix=prefix,
                    )
                    return
                settled = run_end.messages
                close_turn(settled, final_state.status, final_state.error)
                self._checkpoint_save(
                    settled,
                    vars,
                    status=final_state.status,
                    task_result=run_end.output,
                )
                committed = True
                run_end = self._run_after_run_end_hook(run_end)
                model_response._settled_output = run_end.output
            finally:
                release(settled, committed)

        async def finalize_async(final_state):
            settled = stream_messages
            committed = False
            try:
                append_stream_history(final_state)
                try:
                    forced = final_state.status != "completed"
                    retry = self._schedule_truncated_response_retry(
                        settled,
                        final_state.response_type,
                        final_state.output,
                        final_state.metadata,
                        forced=forced,
                    )
                    if retry:
                        await self._acheckpoint_save(settled, vars)
                        complete = False
                    else:
                        run_end = prepare(final_state)
                        complete = await self._aready_to_complete(
                            settled, vars, force=forced
                        )
                    if complete:
                        run_end = await self._arun_run_end_hook(
                            "before_run_end", run_end
                        )
                except (Exception, asyncio.CancelledError) as error:
                    outcome = self._terminal_error_outcome(error)
                    _seal_terminal_steering(self, settled, error)
                    close_turn(settled, outcome, error)
                    await self._acheckpoint_save(settled, vars, status=outcome)
                    committed = True
                    raise
                if not complete:
                    if not retry:
                        model_response._settled_output = run_end.output
                    # Publish the durable intermediate history and release this
                    # provider stream's claim before a successor can claim it.
                    release(settled, True)
                    prefix = self._truncated_response_prefix() if retry else None
                    result = await self._aexecute_prepared_run(
                        None,
                        {
                            "messages": messages,
                            "vars": vars,
                            "scope": scope,
                            "model_preference": model_preference,
                            "tool_filter": tool_filter,
                        },
                        continuation=True,
                    )
                    model_response._set_continuation(
                        self._steering_stream_result(result),
                        output_prefix=prefix,
                    )
                    return
                settled = run_end.messages
                close_turn(settled, final_state.status, final_state.error)
                await self._acheckpoint_save(
                    settled,
                    vars,
                    status=final_state.status,
                    task_result=run_end.output,
                )
                committed = True
                run_end = await self._arun_after_run_end_hook(run_end)
                model_response._settled_output = run_end.output
            finally:
                release(settled, committed)

        try:
            if async_mode:
                model_response.add_finalizer(finalize_async)
            else:
                model_response.add_finalizer(
                    lambda state: context.run(finalize_stream, state)
                )
        except BaseException:
            release(stream_messages, False)
            raise

    _stream_attach = _attach_stream_checkpoint_finalizer

    def _close_interrupted_tool_calls(
        self,
        messages: Union[ChatMessages, List[Mapping[str, Any]], None],
        *,
        reason: str | None = None,
    ) -> None:
        if not isinstance(messages, ChatMessages):
            return
        messages.close_interrupted_tool_calls(reason=reason)
        if messages.get_active_turn() is not None:
            messages.end_turn(
                event="interrupt",
                metadata={"reason": reason} if reason else None,
            )

    def _append_interrupted_tool_response_messages(
        self,
        messages: Union[ChatMessages, List[Mapping[str, Any]]],
        model_response: Union[ModelResponse, ModelStreamResponse],
        *,
        reason: str | None = None,
    ) -> None:
        intents = model_response.get_tool_intents()
        if not intents:
            self._close_interrupted_tool_calls(messages, reason=reason)
            return

        interrupted_outcomes = tuple(
            ToolOutcome.failed(
                intent,
                status="interrupted",
                code="tool_interrupted",
                message=reason or "Tool call interrupted.",
            )
            for intent in intents
        )
        tool_response_messages = model_response.render_tool_outcomes(
            interrupted_outcomes
        )
        self._extend_tool_response_history(messages, tool_response_messages)
        self._close_interrupted_tool_calls(messages, reason=reason)

    # --- Checkpoint Persistence ---

    def _ack_inbox_notifications(self, messages) -> None:
        inbox = self._get_effective_agent_inbox()
        if inbox is not None:
            acknowledged_ids = inbox.delivered_ids() & self._inbox_receipt_ids(messages)
            try:
                inbox.ack(acknowledged_ids)
                self._ack_task_messages(acknowledged_ids)
                self._emit_notification_drain(acknowledged_ids)
            except Exception as error:
                # The durable receipt makes replay safe. Do not turn a committed
                # terminal run into a failed run because inbox cleanup failed.
                warnings.warn(
                    f"Inbox acknowledgement failed after checkpoint: {error}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            try:
                inbox.release()
            except Exception as error:
                warnings.warn(
                    f"Inbox lease cleanup failed after checkpoint: {error}",
                    RuntimeWarning,
                    stacklevel=2,
                )

    def _release_inbox_notifications(
        self, primary_error: BaseException, *, except_ids=()
    ) -> None:
        inbox = self._get_effective_agent_inbox()
        if inbox is not None:
            try:
                if except_ids:
                    inbox.release(except_ids=except_ids)
                else:
                    inbox.release()
            except (
                AbortRequestedError,
                TaskInterruptRequestedError,
                TaskPauseRequestedError,
            ):
                raise
            except Exception as cleanup_error:
                primary_error.add_note(
                    "Inbox lease cleanup failed while handling "
                    f"{type(primary_error).__name__}: "
                    f"{type(cleanup_error).__name__}: {cleanup_error}"
                )

    def _prepare_checkpoint_write(
        self,
        messages: ChatMessages,
        store,
        run,
        tracker,
        *,
        revision,
        namespace: str,
        thread_id: str,
        run_id: str,
        status: str,
        task_result: Any = _TASK_RESULT_UNSET,
        shared_items: list | None = None,
    ):
        """Plan against the observed revision before any write or await.

        Only the built-in serializers may lend live items to the synchronous
        fingerprint check. A custom builder can retain the state it produces.
        """
        build = self._build_checkpoint_state
        borrow = tracker is not None and _native_snapshot(messages, build)
        if borrow or shared_items is not None:
            state = build(
                messages,
                status=status,
                task_result=task_result,
                _snapshot_items=messages._owned_items if borrow else shared_items,
            )
        else:
            state = build(messages, status=status, task_result=task_result)
        if tracker is None:
            return state, None
        plan = plan_append(
            store,
            run,
            state,
            tracker,
            namespace=namespace,
            thread_id=thread_id,
            run_id=run_id,
            expected_revision=revision,
            owner=messages._prefix if borrow else None,
        )
        if plan is not None:
            return None, plan
        if borrow:
            state["messages"] = messages._to_state()
        return state, None

    async def _aprepare_checkpoint_write(
        self,
        messages: ChatMessages,
        store,
        run,
        tracker,
        *,
        revision,
        namespace: str,
        thread_id: str,
        run_id: str,
        status: str,
        task_result: Any = _TASK_RESULT_UNSET,
        shared_items: list | None = None,
    ):
        """Freeze the state once, then hash its exposed prefix in a worker."""
        if (
            tracker is None
            or shared_items is not None
            or messages._prefix.exclusive
            or not _native_snapshot(messages, self._build_checkpoint_state)
            or getattr(self._prepare_checkpoint_write, "__func__", None)
            is not AgentConversationMixin._checkpoint_planner
        ):
            return self._prepare_checkpoint_write(
                messages,
                store,
                run,
                tracker,
                revision=revision,
                namespace=namespace,
                thread_id=thread_id,
                run_id=run_id,
                status=status,
                task_result=task_result,
                **({"shared_items": shared_items} if shared_items is not None else {}),
            )
        # Exposed histories need a full rehash for every append attempt. Capture
        # one coherent snapshot including control fields before crossing the
        # await; the worker and fallback commit both use only this snapshot.
        state = self._build_checkpoint_state(
            messages, status=status, task_result=task_result
        )
        runtime = state.get("runtime")
        extensions = (
            runtime.get("extensions", {}) if isinstance(runtime, Mapping) else {}
        )
        loop = asyncio.get_running_loop()
        work = loop.run_in_executor(
            None,
            contextvars.copy_context().run,
            partial(
                plan_append,
                store,
                run,
                state,
                tracker,
                namespace=namespace,
                thread_id=thread_id,
                run_id=run_id,
                expected_revision=revision,
                owner=None,
                extension_state=extensions,
            ),
        )
        cancelled = None
        while not work.done():
            try:
                await asyncio.wait((work,))
            except asyncio.CancelledError as exc:
                cancelled = exc
        if cancelled is not None:
            if not work.cancelled():
                work.exception()
            raise cancelled
        plan = work.result()
        if plan is not None:
            return None, plan
        return state, None

    _checkpoint_planner = _prepare_checkpoint_write
    _acommit_checkpoint_prepare = _aprepare_checkpoint_write

    def _checkpoint_save(
        self,
        messages: Union[ChatMessages, List[Mapping[str, Any]], None],
        _vars: Mapping[str, Any],
        status: str = "running",
        *,
        task_result: Any = _TASK_RESULT_UNSET,
    ) -> None:
        checkpoint_store = self._get_effective_checkpoint_store()
        if checkpoint_store is None or not isinstance(messages, ChatMessages):
            return

        run_id = messages._last_turn_id()
        if run_id is None:
            return

        thread_id = messages.thread_id or new_thread_id()
        namespace = self.get_module_name()
        event = {"event_type": "checkpoint", "status": status}
        run = None
        expected_tracker = None
        expected_revision = None
        try:
            run = get_agent_run()
            if run is not None:
                expected_tracker, expected_revision = tracker_snapshot(run)
            atomic = run is not None and getattr(
                checkpoint_store, "supports_atomic_commit", False
            )
            stamp = (
                self._snapshot_stamp(checkpoint_store, messages, status)
                if atomic and expected_tracker is None
                else None
            )
            state, plan = self._prepare_checkpoint_write(
                messages,
                checkpoint_store,
                run,
                expected_tracker if atomic else None,
                revision=expected_revision,
                namespace=namespace,
                thread_id=thread_id,
                run_id=run_id,
                status=status,
                task_result=task_result,
            )
            if atomic:
                if plan is not None:
                    tail = append_checkpoint(
                        checkpoint_store,
                        namespace,
                        thread_id,
                        run_id,
                        plan,
                        run=run,
                        extensions=run.extension_state,
                        event=event,
                    )
                    replacement = accept_append(plan, tail)
                    commit_tracker(
                        run, expected_tracker, replacement, tail.base.revision
                    )
                else:
                    commit = checkpoint_store.commit_state
                    options = {}
                    if stamp is not None and stamp.matches(
                        messages, state["messages"]["items"]
                    ):
                        # The builder already detached the verified history.
                        # Keep the public store path for custom writers and
                        # recheck the stamp after SQLite returns.
                        options = {
                            "copy_state": False,
                            "saved": stamp.owner.saved,
                            "restore_token": stamp.owner.restore_token,
                        }
                        state = _detach_model_preference(state)
                        commit = checkpoint_store._commit_snapshot
                    committed = commit(
                        namespace,
                        thread_id,
                        run_id,
                        state,
                        expected_revision=expected_revision,
                        extension_state=run.extension_state,
                        event=event,
                        branch_id=run.branch_id,
                        head_item_id=run.head_item_id,
                        **options,
                    )
                    advance_revision(run, committed.revision)
                    replacement = _tracker_after_commit(
                        committed,
                        checkpoint_store,
                        messages,
                        status,
                        stamp=stamp,
                        snapshot=state,
                    )
                    commit_tracker(
                        run, expected_tracker, replacement, committed.revision
                    )
            else:
                invalidate_tracker(run, expected_tracker)
                checkpoint_store.save_state(namespace, thread_id, run_id, state)
        except BaseException as error:
            invalidate_tracker(run, expected_tracker)
            self._release_inbox_notifications(error)
            raise
        self._ack_inbox_notifications(messages)

    def _snapshot_stamp(self, store, messages, status):
        if (
            status in ("running", "streaming")
            and type(store) is SQLiteCheckpointStore
            and store._owns_snapshot_write()
            and _native_snapshot(messages, self._build_checkpoint_state)
            and messages._prefix.exclusive
            and getattr(self._prepare_checkpoint_write, "__func__", None)
            is AgentConversationMixin._checkpoint_planner
            and getattr(self._aprepare_checkpoint_write, "__func__", None)
            is AgentConversationMixin._acommit_checkpoint_prepare
            and getattr(self._acommit_checkpoint_state, "__func__", None)
            is AgentConversationMixin._stream_commit
        ):
            owner = messages._prefix
            return HistoryStamp(owner, owner.edits, len(messages))
        return None

    async def _acheckpoint_save(
        self,
        messages: Union[ChatMessages, List[Mapping[str, Any]], None],
        _vars: Mapping[str, Any],
        status: str = "running",
        *,
        task_result: Any = _TASK_RESULT_UNSET,
        _stream_snapshot: _StreamSnapshot | None = None,
    ) -> None:
        checkpoint_store = self._get_effective_checkpoint_store()
        if checkpoint_store is None or not isinstance(messages, ChatMessages):
            return

        run_id = messages._last_turn_id()
        if run_id is None:
            return

        thread_id = messages.thread_id or new_thread_id()
        namespace = self.get_module_name()
        event = {"event_type": "checkpoint", "status": status}
        run = None
        expected_tracker = None
        expected_revision = None
        try:
            run = get_agent_run()
            if run is not None:
                expected_tracker, expected_revision = tracker_snapshot(run)
            atomic = run is not None and getattr(
                checkpoint_store, "supports_atomic_commit", False
            )
            # Capture before building the copy. An edit while the executor
            # owns the snapshot must not seed the live digest.
            stamp = (
                self._snapshot_stamp(checkpoint_store, messages, status)
                if atomic and expected_tracker is None
                else None
            )
            shared_items = (
                messages._share_checkpoint_items()
                if stamp is not None
                and status == "streaming"
                and _stream_snapshot is not None
                and not hasattr(checkpoint_store, "acommit_state")
                and not checkpoint_store._lock._is_owned()
                else None
            )
            state, plan = await self._aprepare_checkpoint_write(
                messages,
                checkpoint_store,
                run,
                expected_tracker if atomic else None,
                revision=expected_revision,
                namespace=namespace,
                thread_id=thread_id,
                run_id=run_id,
                status=status,
                task_result=task_result,
                **({"shared_items": shared_items} if shared_items is not None else {}),
            )
            if atomic:
                if plan is not None:
                    tail = await self._aappend_checkpoint_state(
                        checkpoint_store,
                        namespace,
                        thread_id,
                        run_id,
                        plan,
                        run=run,
                        event=event,
                    )
                    replacement = accept_append(plan, tail)
                    if (
                        replacement is not None
                        and type(checkpoint_store) is SQLiteCheckpointStore
                    ):
                        _record_stream_append(
                            messages, checkpoint_store, replacement, _stream_snapshot
                        )
                    commit_tracker(
                        run, expected_tracker, replacement, tail.base.revision
                    )
                else:
                    committed = await self._acommit_checkpoint_state(
                        checkpoint_store,
                        namespace,
                        thread_id,
                        run_id,
                        state,
                        messages=messages,
                        expected_revision=expected_revision,
                        run=run,
                        event=event,
                    )
                    advance_revision(run, committed.revision)
                    before = (
                        messages._prefix.saved if _stream_snapshot is not None else None
                    )
                    replacement = _tracker_after_commit(
                        committed,
                        checkpoint_store,
                        messages,
                        status,
                        stamp=stamp,
                        snapshot=state,
                    )
                    commit_tracker(
                        run, expected_tracker, replacement, committed.revision
                    )
                    if (
                        _stream_snapshot is not None
                        and replacement is not None
                        and type(checkpoint_store) is SQLiteCheckpointStore
                        and checkpoint_store.supports_agent_incremental
                        and _native_messages(messages)
                        and committed.state["messages"] is state["messages"]
                        and messages._prefix.saved is not before
                    ):
                        # Shared items need the same protected handoff as an append.
                        _stream_snapshot.record(
                            checkpoint_store, replacement, messages._prefix.saved
                        )
                        _stream_snapshot.items = (
                            state["messages"]["items"] if shared_items is None else None
                        )
            elif hasattr(checkpoint_store, "asave_state"):
                invalidate_tracker(run, expected_tracker)
                await checkpoint_store.asave_state(
                    namespace,
                    thread_id,
                    run_id,
                    state,
                )
            else:
                invalidate_tracker(run, expected_tracker)
                checkpoint_store.save_state(namespace, thread_id, run_id, state)
        except BaseException as error:
            invalidate_tracker(run, expected_tracker)
            self._release_inbox_notifications(error)
            raise
        self._ack_inbox_notifications(messages)

    _stream_save = _acheckpoint_save

    async def _aappend_checkpoint_state(
        self,
        checkpoint_store,
        namespace: str,
        thread_id: str,
        run_id: str,
        plan,
        *,
        run: AgentRun,
        event: Mapping[str, Any],
    ):
        params = {
            "base": plan.base,
            "state_updates": plan.state_updates,
            "message_updates": plan.message_updates,
            "event": event,
            "branch_id": run.branch_id,
            "head_item_id": run.head_item_id,
            "extension_state": run.extension_state,
        }
        append = select_async_append(checkpoint_store)
        if append is not None:
            return await append(namespace, thread_id, run_id, plan.items, **params)
        return checkpoint_store.append_state(
            namespace, thread_id, run_id, plan.items, **params
        )

    async def _acommit_checkpoint_state(
        self,
        checkpoint_store,
        namespace: str,
        thread_id: str,
        run_id: str,
        state: Mapping[str, Any],
        *,
        messages: ChatMessages,
        expected_revision: int,
        run: AgentRun,
        event: Mapping[str, Any],
    ):
        params = {
            "expected_revision": expected_revision,
            "extension_state": run.extension_state,
            "event": event,
            "branch_id": run.branch_id,
            "head_item_id": run.head_item_id,
        }
        if hasattr(checkpoint_store, "acommit_state"):
            return await checkpoint_store.acommit_state(
                namespace, thread_id, run_id, state, **params
            )
        if (
            type(checkpoint_store) is SQLiteCheckpointStore
            and checkpoint_store.supports_agent_incremental
            and _native_snapshot(messages, self._build_checkpoint_state)
            and getattr(self._prepare_checkpoint_write, "__func__", None)
            is AgentConversationMixin._checkpoint_planner
            and getattr(self._aprepare_checkpoint_write, "__func__", None)
            is AgentConversationMixin._acommit_checkpoint_prepare
            and not checkpoint_store._lock._is_owned()
        ):
            # The built-in builder detached the timeline and extensions before
            # this await. Never pass live AgentRun extensions to the writer.
            params["extension_state"] = state["runtime"]["extensions"]
            state = _detach_model_preference(state)
            if messages._prefix.exclusive:
                params["saved"] = messages._prefix.saved
                if messages._prefix.restore_token is not None:
                    params["restore_token"] = messages._prefix.restore_token
            return await checkpoint_store._acommit_snapshot(
                namespace, thread_id, run_id, state, **params
            )
        return checkpoint_store.commit_state(
            namespace, thread_id, run_id, state, **params
        )

    _stream_commit = _acommit_checkpoint_state

    def _checkpoint_interrupted(
        self,
        inputs: Mapping[str, Any],
        exc: BaseException,
    ) -> None:
        self._close_interrupted_tool_calls(
            inputs.get("messages"),
            reason=str(exc),
        )
        self._checkpoint_save(
            inputs.get("messages"),
            inputs.get("vars", {}),
            status="interrupted",
        )

    async def _acheckpoint_interrupted(
        self,
        inputs: Mapping[str, Any],
        exc: BaseException,
    ) -> None:
        self._close_interrupted_tool_calls(
            inputs.get("messages"),
            reason=str(exc),
        )
        await self._acheckpoint_save(
            inputs.get("messages"),
            inputs.get("vars", {}),
            status="interrupted",
        )

    @staticmethod
    def _raise_interrupted_from_abort(
        inputs: Mapping[str, Any],
        exc: BaseException,
    ) -> None:
        if isinstance(exc, AbortRequestedError):
            scope = inputs.get("scope")
            raise TaskInterruptRequestedError(
                scope.run_id if scope is not None else "unknown",
                str(exc),
            ) from exc
        raise exc

    def _build_checkpoint_state(
        self,
        messages: ChatMessages,
        *,
        status: str,
        task_result: Any = _TASK_RESULT_UNSET,
        _snapshot_items: list | None = None,
    ) -> Mapping[str, Any]:
        run = get_agent_run()
        context = (_CURRENT_AGENT_CONTEXT.get() or {}).get(id(self), {})
        execution = get_execution_context()
        scope = context.get("scope") or execution["scope"]
        if run is not None:
            run.head_item_id = (
                _history_for_read(messages)[-1].get("item_id") if messages else None
            )
        from msgflux.runtime.workspace.references import (  # noqa: PLC0415
            encode_workspace_reference,
        )

        workspace_scope = self._workspace_scope(scope)
        workspace_reference = encode_workspace_reference(workspace_scope.workspace)
        policy_state = execution.get("workspace_policy")
        if run is not None and policy_state is not None:
            # msgspec preserves tuples, but incremental control data requires
            # the same lists a persisted policy yields when decoded.
            policy = msgspec.to_builtins(policy_state.current)
            policy["permissions"] = list(policy["permissions"])
            policy["resources"] = list(policy["resources"])
            run.set_extension("workspace_policy", policy)
        if run is not None:
            from msgflux.runtime.workspace.receipts import (  # noqa: PLC0415
                mark_tool_outputs_recorded,
            )

            receipts = run.get_extension("command_receipts", [])
            if receipts:
                run.set_extension(
                    "command_receipts",
                    mark_tool_outputs_recorded(receipts, messages._owned_items),
                )
            if workspace_reference is not None:
                run.set_extension("workspace_reference", workspace_reference)
            runtime_state = run.durable_state()
        elif workspace_reference is not None:
            runtime_state = {
                "schema_version": 1,
                "extensions": {"workspace_reference": workspace_reference},
            }
        else:
            runtime_state = {}
        model_configuration = model_configuration_from_history(messages._owned_items)
        state = {
            "schema_version": 1,
            "model_configuration": (
                msgspec.to_builtins(model_configuration)
                if model_configuration is not None
                else None
            ),
            "status": status,
            "messages": (
                messages._state_with_items(_snapshot_items)
                if _snapshot_items is not None
                else messages._to_state()
            ),
            "runtime": runtime_state,
            "scope": scope.to_dict(),
            "model_preference": context.get("model_preference"),
            "metadata": {
                "namespace": self.get_module_name(),
                "saved_at": utc_now_isoformat(),
            },
        }
        if (
            status == "completed"
            and isinstance(task_result, str)
            and run is not None
            and run.get_extension("truncated_response_retries", 0)
        ):
            state["response_text"] = task_result
        task_handle = execution.get("task_handle")
        if (
            status == "completed"
            and task_result is not _TASK_RESULT_UNSET
            and getattr(task_handle, "task_id", None) == scope.run_id
        ):
            lossless, value = lossless_json_roundtrip(task_result)
            if lossless:
                state["task_result"] = {"value": value}
        return state

    _checkpoint_builder = _build_checkpoint_state

    def _checkpoint_save_on_error(self, inputs: Mapping[str, Any]) -> None:
        if self._get_effective_checkpoint_store() is None:
            return
        messages = inputs.get("messages")
        vars = inputs.get("vars", {})
        if (
            isinstance(messages, ChatMessages)
            and messages.get_active_turn() is not None
        ):
            messages.end_turn(event="fail")
        self._checkpoint_save(messages, vars, status="failed")

    async def _acheckpoint_save_on_error(self, inputs: Mapping[str, Any]) -> None:
        if self._get_effective_checkpoint_store() is None:
            return
        messages = inputs.get("messages")
        vars = inputs.get("vars", {})
        if (
            isinstance(messages, ChatMessages)
            and messages.get_active_turn() is not None
        ):
            messages.end_turn(event="fail")
        await self._acheckpoint_save(messages, vars, status="failed")

    # --- Checkpoint Resume ---

    def _restore_prefix(self, checkpoint_store, owned):
        return (
            HistoryPrefix()
            if owned
            and type(checkpoint_store) is SQLiteCheckpointStore
            and ChatMessages._hydrate_state is ChatMessages._hydrate_implementation
            and ChatMessages._restore_item_ids is ChatMessages._native_restore_ids
            and getattr(self._restore_thread_history, "__func__", None)
            is AgentConversationMixin._restore_thread_history
            and getattr(self._messages_for_restore, "__func__", None)
            is AgentConversationMixin._messages_for_restore
            else None
        )

    def _continue_thread_from_checkpoint(
        self,
        *,
        messages: Optional[Union[ChatMessages, List[Mapping[str, Any]]]],
        vars: Mapping[str, Any],
        model_preference: Optional[Union[str, List[str]]],
        thread_id: str,
        run_id: str,
    ) -> Tuple[
        Optional[Union[ChatMessages, List[Mapping[str, Any]]]],
        Mapping[str, Any],
        Optional[Union[str, List[str]]],
    ]:
        checkpoint_store = self._get_effective_checkpoint_store()
        if checkpoint_store is None or not isinstance(messages, ChatMessages):
            return messages, vars, model_preference
        if messages:
            return messages, vars, model_preference

        namespace = self.get_module_name()
        owned = _can_transfer_history(checkpoint_store, self)
        prefix = self._restore_prefix(checkpoint_store, owned)
        latest = _select_checkpoint_state(
            checkpoint_store,
            namespace,
            thread_id,
            run_id,
            _get_history_origin(),
            allow_current=False,
            prefix=prefix,
        )
        if latest is None:
            return messages, vars, model_preference

        return self._finish_thread_restore(
            latest, thread_id, namespace, vars, model_preference, owned, prefix
        )

    async def _acontinue_thread_from_checkpoint(
        self,
        *,
        messages: Optional[Union[ChatMessages, List[Mapping[str, Any]]]],
        vars: Mapping[str, Any],
        model_preference: Optional[Union[str, List[str]]],
        thread_id: str,
        run_id: str,
    ) -> Tuple[
        Optional[Union[ChatMessages, List[Mapping[str, Any]]]],
        Mapping[str, Any],
        Optional[Union[str, List[str]]],
    ]:
        checkpoint_store = self._get_effective_checkpoint_store()
        if checkpoint_store is None or not isinstance(messages, ChatMessages):
            return messages, vars, model_preference
        if messages:
            return messages, vars, model_preference

        namespace = self.get_module_name()
        owned = _can_transfer_history(checkpoint_store, self)
        prefix = self._restore_prefix(checkpoint_store, owned)
        latest = await _aselect_checkpoint_state(
            checkpoint_store,
            namespace,
            thread_id,
            run_id,
            _get_history_origin(),
            allow_current=False,
            prefix=prefix,
        )
        if latest is None:
            return messages, vars, model_preference

        return self._finish_thread_restore(
            latest, thread_id, namespace, vars, model_preference, owned, prefix
        )

    def _finish_thread_restore(
        self, latest, thread_id, namespace, vars, model_preference, owned, prefix
    ):
        verified = (
            prefix is not None
            and prefix.restored_counts is not None
            and ChatMessages._hydrate_state is ChatMessages._hydrate_implementation
            and ChatMessages._restore_item_ids is ChatMessages._native_restore_ids
        )
        result = self._restore_thread_history(
            latest,
            thread_id,
            namespace,
            vars,
            model_preference,
            owned=owned,
            **({"verified_ids": True} if verified else {}),
        )

        restored = result[0]
        if (
            prefix is not None
            and restored._prefix.exclusive
            and restored._owned_items is latest.get("messages", {}).get("items")
        ):
            # SQLite decodes each occurrence into independent containers.
            restored._prefix.tree_size = len(restored)
            restored._prefix.restore_token = prefix.restore_token
            if prefix.saved is not None and len(restored) == prefix.saved[0]:
                restored._prefix.saved = prefix.saved
                restored._prefix.restored_counts = (
                    prefix.restored_counts if verified else None
                )
        return result

    def _restore_thread_history(
        self,
        latest,
        thread_id,
        namespace,
        vars,
        model_preference,
        *,
        owned: bool,
        verified_ids: bool = False,
    ):
        messages_state = (
            _checkpoint_message_state(latest, decoded=True)
            if verified_ids
            else self._messages_for_restore(latest, owned=owned)
        )
        restored = ChatMessages()
        restored._hydrate_state(
            messages_state,
            take_ownership=owned,
            **({"_verified_ids": True} if verified_ids else {}),
        )
        restored.configure_thread(thread_id=thread_id, namespace=namespace)

        restored_model_preference = (
            model_preference
            if model_preference is not None
            else latest.get("model_preference")
        )
        return restored, vars, restored_model_preference

    def _try_resume_from_checkpoint(
        self,
        messages_kwarg: Optional[Union[ChatMessages, List[Mapping[str, Any]]]],
        *,
        scope: Optional[ExecutionScope] = None,
    ) -> Optional[Mapping[str, Any]]:
        checkpoint_store = self._get_effective_checkpoint_store()
        if checkpoint_store is None:
            return None
        run_id = scope.run_id if scope is not None else None
        if not isinstance(run_id, str) or not run_id:
            return None

        owned = _can_transfer_history(checkpoint_store, self)
        effective_thread_id = self._resolve_thread_id(
            messages=messages_kwarg,
            thread_id=scope.thread_id if scope is not None else None,
        )
        state = checkpoint_store.load_state(
            self.get_module_name(),
            effective_thread_id,
            run_id,
        )
        return self._resume_checkpoint_state(
            state, effective_thread_id, run_id, scope, owned=owned
        )

    async def _atry_resume_from_checkpoint(
        self,
        messages_kwarg: Optional[Union[ChatMessages, List[Mapping[str, Any]]]],
        *,
        scope: Optional[ExecutionScope] = None,
    ) -> Optional[Mapping[str, Any]]:
        checkpoint_store = self._get_effective_checkpoint_store()
        if checkpoint_store is None:
            return None
        run_id = scope.run_id if scope is not None else None
        if not isinstance(run_id, str) or not run_id:
            return None

        owned = _can_transfer_history(checkpoint_store, self)
        effective_thread_id = self._resolve_thread_id(
            messages=messages_kwarg,
            thread_id=scope.thread_id if scope is not None else None,
        )
        state = await _aload_checkpoint(
            checkpoint_store, self.get_module_name(), effective_thread_id, run_id
        )

        return self._resume_checkpoint_state(
            state, effective_thread_id, run_id, scope, owned=owned
        )

    def _resume_checkpoint_state(
        self,
        state: Mapping[str, Any] | None,
        effective_thread_id: str,
        run_id: str,
        scope: ExecutionScope | None,
        *,
        owned: bool = False,
    ) -> Mapping[str, Any] | None:
        if state is None:
            return None
        if state.get("status") in {"completed", "interrupted"}:
            raise ValueError(
                f"Run `{run_id}` already reached terminal status "
                f"`{state.get('status')}`. Use a new run_id to continue thread "
                f"`{effective_thread_id}`."
            )

        messages_state = self._messages_for_restore(state, owned=owned)
        self._validate_checkpoint_command_receipts(state)
        self._validate_checkpoint_workspace(state, scope=scope)

        self._restore_agent_run(state, effective_thread_id, run_id)
        restored = ChatMessages()
        restored._hydrate_state(messages_state, take_ownership=owned)
        if restored._last_turn_id() != run_id:
            restored.begin_turn(turn_id=run_id)
        elif restored.get_active_turn() is None:
            restored.resume_turn(run_id, metadata={"source": "checkpoint"})
        effective_scope = (scope or get_execution_context()["scope"]).with_overrides(
            thread_id=effective_thread_id,
            namespace=self.get_module_name(),
            run_id=run_id,
            parent_run_id=state.get("scope", {}).get("parent_run_id"),
            root_run_id=state.get("scope", {}).get("root_run_id"),
        )
        return {
            "messages": restored,
            "model_preference": state.get("model_preference"),
            "scope": effective_scope,
        }

    @staticmethod
    def _validate_checkpoint_command_receipts(state) -> None:
        from msgflux.exceptions import TaskPauseRequestedError  # noqa: PLC0415
        from msgflux.runtime.workspace.receipts import (  # noqa: PLC0415
            decode_command_receipt,
            mark_tool_outputs_recorded,
            resolved_command_execution_ids,
            unresolved_command_receipts,
        )

        receipts = _checkpoint_command_receipts(state)
        if not receipts:
            return
        extensions = state["runtime"]["extensions"]
        receipts = [decode_command_receipt(item) for item in receipts]
        reconciled = resolved_command_execution_ids(extensions, receipts=receipts)
        messages = state.get("messages", {}).get("items", [])
        receipts = [
            decode_command_receipt(item)
            for item in mark_tool_outputs_recorded(receipts, messages)
        ]
        if any(
            receipt.execution_id not in reconciled
            for receipt in unresolved_command_receipts(receipts)
        ):
            raise TaskPauseRequestedError(
                message=(
                    "Workspace command outcome requires host reconciliation before "
                    "this Agent run can resume."
                )
            )

    def _validate_checkpoint_workspace(self, state, *, scope=None) -> None:
        from msgflux.exceptions import TaskPauseRequestedError  # noqa: PLC0415
        from msgflux.runtime.workspace.references import (  # noqa: PLC0415
            WorkspaceCwdMismatchError,
            validate_workspace_reference,
        )

        reference = (
            state.get("runtime", {}).get("extensions", {}).get("workspace_reference")
        )
        active = scope
        if active is None:
            active = (_CURRENT_AGENT_CONTEXT.get() or {}).get(id(self), {}).get("scope")
        if active is None:
            active = get_execution_context().get("scope")
        effective = self._workspace_scope(active)
        try:
            validate_workspace_reference(reference, effective.workspace)
        except WorkspaceCwdMismatchError as error:
            raise TaskPauseRequestedError(message=str(error)) from error

    def _restore_agent_run(self, state, thread_id, run_id) -> None:
        current = get_agent_run()
        if current is None:
            return
        restored = AgentRun.from_durable_state(
            state.get("runtime"),
            namespace=self.get_module_name(),
            thread_id=thread_id,
            run_id=run_id,
        )
        restored.revision = state.get("_checkpoint", {}).get("revision", 0)
        restored.namespace = self.get_module_name()
        restored.thread_id = thread_id
        restored.run_id = run_id
        current.__dict__.update(restored.__dict__)
        # A restored run has no in-process append provenance. The first save
        # seeds it from a full commit instead of pairing load_state with a tail.
        current._checkpoint_tracker = None

    # --- Configuration ---
