"""Resolve thread effort against the active model and admit durable updates."""

import asyncio

from msgflux.models.profiles.catalog import discover_profiles
from msgflux.runtime.service.records import ThreadReasoningEffort


async def reasoning_effort_status(store, thread_id, session):
    """Read the saved selection and discover levels for a fixed chat model."""
    agent = session.agent
    scope = session.scope(thread_id)

    def read_current():
        with session.context(scope):
            return agent.get_reasoning_effort(scope=scope)

    current = await asyncio.to_thread(read_current)
    desired = await asyncio.to_thread(store.thread_effort, thread_id)
    pending = desired if desired != current else None
    model = agent.model
    provider = getattr(model, "provider", None)
    model_id = getattr(model, "model_id", None)
    supports_effort = getattr(model, "supports_reasoning_effort", None)
    if not (
        isinstance(provider, str)
        and isinstance(model_id, str)
        and callable(supports_effort)
        and supports_effort()
    ):
        return ThreadReasoningEffort(current, pending, ())
    profiles = await asyncio.to_thread(discover_profiles, (provider,))
    profile = profiles.get(provider)
    entry = profile.models.get(model_id) if profile else None
    options = entry.capabilities.reasoning_efforts if entry else ()
    supports_update = getattr(model, "supports_reasoning_update", None)
    return ThreadReasoningEffort(
        current, pending, options, bool(callable(supports_update) and supports_update())
    )


def apply_admitted_effort(record, worker):
    """Deliver a saved selection through the Agent's model-configuration inbox."""
    if record.reasoning_effort is None:
        return
    agent = worker.session.agent
    # Inspect the latest checkpoint, including the current run on recovery.
    thread_scope = worker.session.scope(record.receipt.thread_id)
    if record.reasoning_effort == agent.get_reasoning_effort(scope=thread_scope):
        return
    inbox = agent._get_scoped_agent_inbox(worker.scope)
    inbox.set_reasoning_effort(record.reasoning_effort)
