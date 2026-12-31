"""Read-only projections for service inspection."""

from msgflux.exceptions import TaskPauseRequestedError
from msgflux.models.gateway import ModelGateway


def thread_model_status(agent, scope):
    """Read the thread's model and last persisted reasoning selection."""
    model = agent.model
    if isinstance(model, ModelGateway):
        last = agent.get_last_model_metadata(scope=scope)
        model = next(
            (
                candidate
                for candidate in model.models
                if last
                and candidate.provider == last.get("provider")
                and candidate.model_id == last.get("model_id")
                and getattr(candidate, "api_mode", None) == last.get("api_mode")
            ),
            None,
        )
    model_id = getattr(model, "model_id", None)
    provider = getattr(model, "provider", None)
    effort = agent.get_reasoning_effort(scope=scope)
    capacity = getattr(model, "context_capacity", None)
    return (
        model_id if isinstance(model_id, str) else None,
        provider if isinstance(provider, str) else None,
        effort if isinstance(effort, str) else None,
        capacity if type(capacity) is int and capacity > 0 else None,
    )


def admission_evidence(admission, namespace, owner_id, local_worker):
    """Describe ownership without exposing identities or asserting quiescence."""
    if admission is None:
        return True, [
            "No admission exists; checkpoint import requires host-established "
            "worker quiescence."
        ]
    receipt = admission.receipt
    reasons = [receipt.error] if receipt.error else []
    requires_quiescence = (
        receipt.status in {"running", "paused", "failed"}
        and not local_worker
        and admission.owner_id != owner_id
    )
    if local_worker:
        reasons.append("A local worker is currently active.")
    elif requires_quiescence:
        reasons.append(
            "This started attempt has no local worker; establish "
            "old-worker quiescence before recovery."
        )
    if admission.namespace != namespace:
        reasons.append("The admission namespace does not match the current session.")
    return requires_quiescence, reasons


def approval_evidence(checkpoint):
    """Summarize the saved batch without returning invocation or review data."""
    pending = (
        checkpoint.get("runtime", {}).get("extensions", {}).get("pending_approvals")
    )
    if pending is None:
        return None, 0, ()
    if not isinstance(pending, dict):
        return "uncertain", 0, ("Pending approval record is malformed.",)
    if pending.get("schema_version") != 1:
        return "uncertain", 0, ("Pending approval schema is unsupported.",)
    requests = pending.get("requests")
    if not isinstance(requests, dict):
        return "uncertain", 0, ("Pending approval requests are malformed.",)
    return _approval_phase_evidence(pending.get("phase"), len(requests))


def _approval_phase_evidence(phase, count):
    if phase is None:
        if count:
            return (
                "awaiting_decision",
                count,
                ("Pending approvals await a host decision.",),
            )
        return None, 0, ()
    if not isinstance(phase, str) or not phase:
        return "uncertain", count, ("Pending approval phase is malformed.",)
    if phase in {"awaiting_decision", "awaiting-decision"}:
        reasons = ("Pending approvals await a host decision.",) if count else ()
        return phase, count, reasons
    if phase == "approved":
        return phase, count, ()
    if phase in {"executing", "uncertain"}:
        return (
            phase,
            count,
            ("Pending approval execution requires host reconciliation.",),
        )
    return "uncertain", count, ("Pending approval phase is unsupported.",)


def checkpoint_reasons(session, checkpoint, thread_id, run_id, *, scope=None):
    """Use Agent recovery guards to retain their concrete refusal reasons."""
    reasons = []
    if checkpoint.get("status") not in {"completed", "interrupted"}:
        latest = session.checkpoint_store.load_latest_run(session.namespace, thread_id)
        if latest is not None and latest.get("scope", {}).get("run_id") != run_id:
            reasons.append("Only the latest unfinished run can resume.")
    try:
        session.agent._validate_checkpoint_command_receipts(checkpoint)
    except TaskPauseRequestedError as exc:
        reasons.append(str(exc))
    try:
        active_scope = scope or session.scope(thread_id, run_id=run_id)
        with session.context(active_scope):
            session.agent._validate_checkpoint_workspace(checkpoint)
    except TaskPauseRequestedError as exc:
        reasons.append(str(exc))
    return reasons
