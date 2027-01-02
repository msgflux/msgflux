"""Host-only reconciliation of uncertain Agent tool batches."""

from collections.abc import Mapping
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any

import msgspec

from msgflux.chat_messages import ChatMessages
from msgflux.data.stores.base import CheckpointConflictError
from msgflux.models.codecs.tool_transport import (
    render_native_output,
    validate_native_calls,
)
from msgflux.runtime.approvals.feedback import append_review_feedback
from msgflux.runtime.approvals.records import require_name
from msgflux.utils.msgspec import msgspec_loads

PENDING_KEY = "pending_approvals"
RECEIPTS_KEY = "approval_reconciliations"
RETIRED_TOOL_CALL_IDS_KEY = "retired_tool_call_ids"
_MISSING = object()


def _retired_tool_call_ids(extensions):
    """Read the run-local retirement fence, failing closed on ambiguous state."""
    if not isinstance(extensions, Mapping):
        return set(), True
    marker = extensions.get(RETIRED_TOOL_CALL_IDS_KEY, _MISSING)
    if marker is not _MISSING:
        if (
            not isinstance(marker, list)
            or any(type(call_id) is not str or not call_id for call_id in marker)
            or marker != sorted(set(marker))
        ):
            return set(), True
        return set(marker), False

    receipts = extensions.get(RECEIPTS_KEY, {})
    if not isinstance(receipts, Mapping):
        return set(), True
    retired = set()
    for receipt in receipts.values():
        if not isinstance(receipt, Mapping):
            return set(), True
        results = receipt.get("results", _MISSING)
        if results is None and receipt.get("abandon") is True:
            # Legacy abandoned receipts omit the IDs; do not assume replay is safe.
            return set(), True
        if not isinstance(results, Mapping) or any(
            type(call_id) is not str or not call_id or type(result) is not str
            for call_id, result in results.items()
        ):
            return set(), True
        retired.update(results)
    return retired, False


def inspect_batch(store, namespace, thread_id, run_id):
    if store is None or not store.supports_atomic_commit:
        raise ValueError("Reconciliation requires atomic checkpoints")
    state = store.load_state(namespace, thread_id, run_id)
    if state is None:
        raise ValueError("Checkpoint run not found")
    return deepcopy(dict(state))


def _resolve_command_receipts_for_batch(  # noqa: C901
    extensions, messages, call_ids, run_id
):
    """Resolve only the latest matching command receipt from this approved batch."""
    from msgflux.runtime.workspace.receipts import (  # noqa: PLC0415
        decode_command_receipt,
        retain_command_receipts,
    )

    current = extensions.get("command_receipts", [])
    if not isinstance(current, list):
        raise ValueError("Command receipt extension is malformed")
    receipts = [decode_command_receipt(item) for item in current]
    outputs: dict[str, list[int]] = {}
    for index, item in enumerate(messages._to_state().get("items", [])):
        if not isinstance(item, Mapping):
            continue
        call_id = item.get("tool_call_id")
        if item.get("type") == "function_call_output":
            call_id = item.get("call_id", call_id)
        if isinstance(call_id, str) and call_id in call_ids:
            outputs.setdefault(call_id, []).append(index)
    latest: dict[str, Any] = {}
    for receipt in receipts:
        if (
            receipt.run_id == run_id
            and receipt.tool_call_id in call_ids
            and receipt.message_offset is not None
            and receipt.unresolved
        ):
            prior = latest.get(receipt.tool_call_id)
            if prior is None or receipt.message_offset > prior.message_offset:
                latest[receipt.tool_call_id] = receipt
    now = datetime.now(UTC).isoformat()
    for call_id, receipt in latest.items():
        if any(index >= receipt.message_offset for index in outputs.get(call_id, [])):
            reconciled = msgspec.structs.replace(
                receipt,
                state="reconciled",
                tool_output_recorded=True,
                updated_at=now,
            )
            current = retain_command_receipts(current, reconciled)
    if current:
        extensions["command_receipts"] = current


def _validate_decision(
    expected_revision,
    decision_id,
    decided_by,
    reason,
    worker_stopped,
    results,
    abandon,
):
    require_name(decision_id)
    require_name(decided_by)
    require_name(reason)
    if worker_stopped is not True:
        raise ValueError("Host must confirm that the previous worker has stopped")
    if type(expected_revision) is not int or expected_revision < 0:
        raise ValueError("expected_revision must be a non-negative integer")
    if type(abandon) is not bool or (abandon and results is not None):
        raise ValueError("Choose confirmed results or abandon, not both")
    if not abandon and (
        not isinstance(results, Mapping)
        or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in results.items()
        )
    ):
        raise ValueError("Results must map every call ID to confirmed text")
    return {
        "decision_id": decision_id,
        "decided_by": decided_by,
        "reason": reason,
        "expected_revision": expected_revision,
        "abandon": abandon,
        "results": dict(results) if results is not None else None,
    }


def reconcile_batch(  # noqa: C901
    store,
    namespace,
    thread_id,
    run_id,
    *,
    expected_revision,
    decision_id,
    decided_by,
    reason,
    worker_stopped,
    results=None,
    abandon=False,
):
    """Commit confirmed observations; host authentication/quiescence are required."""
    decision = _validate_decision(
        expected_revision,
        decision_id,
        decided_by,
        reason,
        worker_stopped,
        results,
        abandon,
    )
    state = inspect_batch(store, namespace, thread_id, run_id)
    extensions = state.get("runtime", {}).get("extensions", {})
    receipts = extensions.setdefault(RECEIPTS_KEY, {})
    previous = receipts.get(decision_id)
    if previous is not None:
        if previous != decision:
            raise CheckpointConflictError("Reconciliation decision ID was reused")
        return deepcopy(previous)
    if state.get("_checkpoint", {}).get("revision", 0) != expected_revision:
        raise CheckpointConflictError("Reconciliation checkpoint revision changed")
    pending = extensions.get(PENDING_KEY)
    if not pending or pending.get("schema_version") != 1:
        raise ValueError("No supported pending approval batch")
    if pending.get("phase") != "executing":
        raise ValueError("Only uncertain executing batches can be reconciled")
    validate_native_calls(pending.get("native_calls", {}), pending["intents"])
    call_ids = [intent["id"] for intent in pending["intents"]]
    if not abandon and set(results) != set(call_ids):
        raise ValueError("Reconciliation requires results for the entire batch")
    retired_ids, fail_closed = _retired_tool_call_ids(extensions)
    if fail_closed:
        raise ValueError("Approval retirement state is malformed or ambiguous")
    extensions[RETIRED_TOOL_CALL_IDS_KEY] = sorted(retired_ids | set(call_ids))
    messages = ChatMessages()
    messages._hydrate_state(state["messages"])
    if messages.get_active_turn() is None:
        messages.resume_turn(run_id, metadata={"source": "reconciliation"})
    for call_id in call_ids:
        native = pending.get("native_calls", {}).get(call_id)
        if native is not None:
            messages.append(
                render_native_output(
                    call_id,
                    None if abandon else msgspec_loads(results[call_id]),
                    native,
                    error="Host abandoned this run; external effects are unconfirmed."
                    if abandon
                    else None,
                )
            )
            continue
        messages.append(
            {
                "type": "function_call_output",
                "call_id": call_id,
                "output": (
                    "Host abandoned this run; external effects are unconfirmed."
                    if abandon
                    else results[call_id]
                ),
            }
        )
    append_review_feedback(messages, pending)
    messages.end_turn(event="interrupt" if abandon else "pause")
    state["messages"] = messages._to_state()
    state["status"] = "interrupted" if abandon else "paused"
    del extensions[PENDING_KEY]
    if not abandon:
        _resolve_command_receipts_for_batch(extensions, messages, call_ids, run_id)
    receipts[decision_id] = decision
    store.commit_state(
        namespace,
        thread_id,
        run_id,
        state,
        expected_revision=expected_revision,
        extension_state=extensions,
        head_item_id=messages[-1]["item_id"],
        event={
            "event_type": "approval.reconciled",
            "decision_id": decision_id,
            "decided_by": decided_by,
            "abandon": abandon,
            "tool_call_ids": call_ids,
        },
    )
    return deepcopy(decision)
