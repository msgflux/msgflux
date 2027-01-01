"""Trace detached service attempts without carrying frontend ContextVars."""

import asyncio
from contextlib import contextmanager
from functools import lru_cache
from time import perf_counter

import msgspec
from opentelemetry import metrics, trace
from opentelemetry.context import Context
from opentelemetry.trace import Link, SpanContext, SpanKind, StatusCode


def execution_trigger() -> SpanContext | None:
    """Retain only the caller's immutable trace identity, never its context."""
    context = trace.get_current_span().get_span_context()
    return context if context.is_valid else None


@contextmanager
def execution_span(receipt, agent_id: str, trigger: SpanContext | None):
    """Create one independent trace for a claimed execution attempt."""
    with trace.get_tracer(__name__).start_as_current_span(
        "msgflux.service.execute",
        context=Context(),
        kind=SpanKind.CONSUMER,
        links=[Link(trigger)] if trigger is not None else [],
        attributes={
            "msgflux.agent_id": agent_id,
            "msgflux.thread_id": receipt.thread_id,
            "msgflux.run_id": receipt.run_id,
            "msgflux.request_id": receipt.request_id,
            "msgflux.admission.revision": receipt.revision,
        },
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        try:
            yield span
        except asyncio.CancelledError:
            finish_execution_span(span, "interrupted", "CancelledError")
            raise
        except BaseException as exc:
            # Exception messages may contain prompts, paths or credentials.
            finish_execution_span(span, "failed", type(exc).__name__)
            raise


def finish_execution_span(span, status: str, error_type: str | None = None) -> None:
    span.set_attribute("msgflux.run.status", status)
    if error_type:
        key = "error.type" if status == "failed" else "msgflux.run.stop_reason"
        span.set_attribute(key, error_type)
    if status == "failed":
        span.set_status(StatusCode.ERROR)
    elif status == "completed":
        span.set_status(StatusCode.OK)


_SOURCES = {"schedule": "schedule", "mcp_event": "mcp"}


class DispatchObservation(msgspec.Struct):
    outcome: str = "interrupted"
    run_id: str | None = None
    failure: str | None = None


def delivery_telemetry():
    return _instruments(trace.get_tracer_provider(), metrics.get_meter_provider())


@lru_cache(maxsize=1)
def _instruments(tracer_provider, meter_provider):
    # Proxy meter providers retain each instrument until a host installs its SDK.
    return DeliveryTelemetry(tracer_provider, meter_provider)


class DeliveryTelemetry:
    """Shared instruments, backed by the host providers."""

    def __init__(self, tracer_provider, meter_provider):
        self._tracer = tracer_provider.get_tracer(__name__)
        meter = meter_provider.get_meter(__name__)
        self._attempts = meter.create_counter("msgflux.service.delivery.attempts")
        self._wait = meter.create_histogram("msgflux.service.delivery.wait", unit="s")
        self._duration = meter.create_histogram(
            "msgflux.service.delivery.duration", unit="s"
        )

    def enqueue(self):
        return self._tracer.start_as_current_span(
            "msgflux.service.enqueue",
            kind=SpanKind.PRODUCER,
            record_exception=False,
            set_status_on_exception=False,
        )

    @contextmanager
    def dispatch(self, item, claimed_at, workers):
        # Aliases, arbitrary source strings and payload fields are untrusted.
        source = _SOURCES.get(
            item.source, "event" if item.source.endswith("_event") else "other"
        )
        wait = max(0.0, claimed_at - item.available_at)
        started = perf_counter()
        with self._tracer.start_as_current_span(
            "msgflux.service.dispatch",
            kind=SpanKind.CONSUMER,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            if span.is_recording():
                span.set_attributes(
                    {
                        "msgflux.delivery_id": item.delivery_id,
                        "msgflux.thread_id": item.thread_id,
                        "msgflux.delivery.source": source,
                        "msgflux.delivery.attempt": item.attempts,
                        "msgflux.delivery.wait_seconds": wait,
                        "msgflux.service.active_runs": workers,
                    }
                )
            observation = DispatchObservation()
            try:
                yield observation
            except asyncio.CancelledError:
                raise
            except BaseException:
                observation.outcome = "dispatch_error"
                raise
            finally:
                outcome = observation.outcome
                if span.is_recording():
                    span.set_attribute("msgflux.delivery.outcome", outcome)
                    if observation.run_id:
                        span.set_attribute("msgflux.run_id", observation.run_id)
                    if observation.failure:
                        span.set_attribute(
                            "msgflux.delivery.reason", observation.failure
                        )
                    if outcome in ("dispatch_error", "dead_letter"):
                        span.set_status(StatusCode.ERROR)
                labels = {"source": source, "outcome": outcome}
                self._attempts.add(1, labels)
                self._duration.record(perf_counter() - started, labels)
                if outcome in ("started", "queued"):
                    self._wait.record(wait, labels)
