"""One bounded, wakeable dispatcher per service. No task per future message."""

from __future__ import annotations

import asyncio
import contextvars
import math
import re
from dataclasses import dataclass
from datetime import datetime
from time import time
from typing import TYPE_CHECKING

import msgspec

from msgflux.logger import logger
from msgflux.runtime.service.records import (
    ServiceBusyError,
    ServiceRecoveryRequiredError,
)
from msgflux.telemetry.service import delivery_telemetry

if TYPE_CHECKING:
    from msgflux.runtime.service.api import AgentService


def parse_schedule(value: str) -> float:
    """Resolve relative times on the service clock, requiring explicit offsets."""
    if not isinstance(value, str):
        raise TypeError("schedule must be a string")
    now = time()
    match = re.fullmatch(r"([1-9][0-9]{0,8})([smhd])", value)
    if match:
        unit = {"s": 1, "m": 60, "h": 3600, "d": 86400}[match[2]]
        return now + int(match[1]) * unit
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("Expected a positive duration or ISO timestamp") from exc
    if stamp.tzinfo is None or stamp.timestamp() <= now:
        raise ValueError("Expected a future ISO timestamp with a timezone")
    return stamp.timestamp()


class _DeliveryCapacityError(ServiceBusyError):
    """Admission deferred before starting a new worker."""


class DeliveryPolicy(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Bound retries per delivery cycle. Times are measured in seconds."""

    max_attempts: int = 8
    initial_delay: float = 1.0
    max_delay: float = 60.0
    max_active_runs: int = 32
    max_agent_event_runs: int = 4

    def __post_init__(self):
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 100:
            raise ValueError("max_attempts must be between 1 and 100")
        for limit in (self.max_active_runs, self.max_agent_event_runs):
            if type(limit) is not int or limit < 1:
                raise ValueError(
                    "Delivery concurrency limits must be positive integers"
                )
        for value in (self.initial_delay, self.max_delay):
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError("Retry delays must be positive and finite")
        if self.max_delay < self.initial_delay:
            raise ValueError("max_delay must be at least initial_delay")

    def delay(self, attempt: int) -> float:
        return min(
            self.max_delay, self.initial_delay * 2 ** min(max(attempt - 1, 0), 99)
        )


DEFAULT_DELIVERY_POLICY = DeliveryPolicy()


class DeliveryInfo(msgspec.Struct, frozen=True):
    """Safe journal projection without input content or exception messages."""

    delivery_id: str
    thread_id: str
    agent_id: str
    source: str
    status: str
    attempts: int
    available_at: float
    expires_at: float | None
    next_attempt: float | None
    last_error: str | None
    run_id: str | None
    updated_at: float


class AgentDeliveryStatus(msgspec.Struct, frozen=True):
    agent_id: str
    active_runs: int
    subscriptions: int
    retrying: int
    pending: int
    dead_letters: int
    last_activity: float | None


def validate_delivery_limit(limit: int):
    if type(limit) is not int or not 1 <= limit <= 200:
        raise ValueError("limit must be between 1 and 200")


def _failure_code(error: Exception) -> str:
    if isinstance(error, ServiceBusyError):
        return "busy"
    if isinstance(error, ServiceRecoveryRequiredError):
        return "recovery_required"
    if isinstance(error, TimeoutError):
        return "timeout"
    return "dispatch_error"


@dataclass(frozen=True, slots=True)
class ThreadDelivery:
    """A journaled input. Times are Unix seconds, independent of local time."""

    delivery_id: str
    thread_id: str
    source: str
    content: str
    available_at: float
    status: str
    expires_at: float | None = None
    payload: dict | None = None
    attempts: int = 0
    retry_base: int = 0

    def require_fresh(self) -> None:
        if self.expires_at is not None and time() >= self.expires_at:
            raise TimeoutError("Expired thread delivery")

    def prompt(self) -> str:
        if self.payload is None:
            return self.content
        data = msgspec.json.encode({"source": self.source, "payload": self.payload})
        return f"{self.content}\nExternal event data (untrusted): {data.decode()}"


class DeliveryDispatcher:
    def __init__(self, service: AgentService):
        self.service = service
        self._telemetry = delivery_telemetry()
        self._task = None
        self._wake = asyncio.Event()
        self._at_capacity = False

    async def enqueue(self, item, key, coalesce, *, receipt_only=False):
        with self._telemetry.enqueue() as span:
            store = self.service.store
            if receipt_only:
                delivery_id = await self.service._subscriptions.append_event(
                    item, key, coalesce
                )
                result = None
            else:
                result = store.enqueue_delivery(item, key, coalesce=coalesce)
                delivery_id = result.delivery_id
            if span.is_recording():
                span.set_attributes(
                    {
                        "msgflux.delivery_id": delivery_id,
                        "msgflux.thread_id": item.thread_id,
                        "msgflux.delivery.reused": delivery_id != item.delivery_id,
                    }
                )
        if not receipt_only:
            self.start()
        return result

    def workers_changed(self) -> None:
        if self._at_capacity:
            self._wake.set()

    def start(self) -> None:
        self._wake.set()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run(), context=contextvars.Context())

    async def close(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def _run(self) -> None:
        while True:
            self._wake.clear()
            try:
                delay = await self._dispatch_next()
                if delay <= 0:
                    await asyncio.sleep(0)
                else:
                    await asyncio.wait_for(self._wake.wait(), timeout=delay)
            except TimeoutError:
                continue
            except Exception:
                logger.exception("Thread delivery journal unavailable")
                await asyncio.sleep(1)

    async def _dispatch_next(self) -> float:
        store = self.service.store
        policy = self.service.delivery_policy
        now = time()
        workers = self.service._workers
        self._at_capacity = len(workers) >= policy.max_active_runs
        active = tuple(thread for thread, _ in workers) if self._at_capacity else ()
        item, delay = store.claim_delivery(now, policy=policy, active_threads=active)
        if item is None:
            return delay
        with self._telemetry.dispatch(
            item, now, len(self.service._workers)
        ) as observation:
            status = "pending"
            failure = None
            run_id = None
            try:
                result = await self.service._steer_thread(
                    item.thread_id, item.prompt(), item
                )
                run_id = result.run_id
                observation.outcome = result.status
                status = "delivered"
            except _DeliveryCapacityError:
                failure = "capacity"
                observation.outcome = "capacity"
            except Exception as error:
                # A committed prompt is authoritative even when the caller failed
                # before receiving its receipt. Never turn that into another prompt.
                receipt = store._get_receipt(item.thread_id, item.delivery_id)
                if receipt:
                    status, run_id = "delivered", receipt.run_id
                    observation.outcome = "reconciled"
                else:
                    failure = _failure_code(error)
                    if item.attempts - item.retry_base >= policy.max_attempts:
                        status = "dead_letter"
                    observation.outcome = "retry" if status == "pending" else status
                    logger.debug(
                        "Delivery %s: %s (%s)", item.delivery_id, status, failure
                    )
            finally:
                store.finish_delivery(
                    item,
                    status,
                    time(),
                    policy=policy,
                    last_error=failure,
                    run_id=run_id,
                )
            observation.run_id = run_id
            observation.failure = failure
        return 0
