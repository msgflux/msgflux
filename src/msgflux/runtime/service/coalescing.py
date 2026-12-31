"""Bounded event windows in the delivery journal. No per-window tasks."""

from __future__ import annotations

import math
import re
from dataclasses import replace
from typing import Literal

import msgspec

from msgflux.runtime.service.delivery import ThreadDelivery


class CoalescePolicy(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Aggregate after routing and filtering. Numeric windows are in seconds."""

    strategy: Literal["merge", "latest", "debounce"]
    window: str | float
    max_events: int = 50

    def __post_init__(self):
        if self.strategy not in ("merge", "latest", "debounce"):
            raise ValueError("Invalid coalescing strategy")
        if type(self.max_events) is not int or not 2 <= self.max_events <= 256:
            raise ValueError("max_events must be between 2 and 256")
        if not math.isfinite(self.seconds) or not 0 < self.seconds <= 86400:
            raise ValueError("Coalescing window must be positive and at most one day")

    @property
    def seconds(self) -> float:
        if type(self.window) in (int, float):
            return float(self.window)
        match = re.fullmatch(r"([1-9][0-9]{0,8})(ms|s|m|h)", str(self.window))
        if not match:
            raise ValueError("Use seconds or a window like 500ms, 15s, 3m or 1h")
        return int(match[1]) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[match[2]]


def prepare_batch(connection, item: ThreadDelivery, policy: CoalescePolicy):
    """Called under BEGIN IMMEDIATE so claims cannot race a growing batch."""
    now = item.available_at
    sid = item.payload["subscription_id"]
    row = connection.execute(
        """SELECT delivery_id, available_at, expires_at, payload FROM service_deliveries
        WHERE delivery_id=(SELECT delivery_id FROM service_event_members
        WHERE thread_id=? AND subscription_id=? ORDER BY rowid DESC LIMIT 1)
        AND status='pending' AND attempts=0 AND available_at>?""",
        (item.thread_id, sid, now),
    ).fetchone()
    payload = dict(item.payload)
    if policy.strategy == "merge":
        member = {k: payload.pop(k) for k in ("event_id", "timestamp", "data")}
        payload["events"] = [member]
    due = now + policy.seconds
    expiry = item.expires_at
    count = 1
    if row:
        previous = msgspec.json.decode(row["payload"])
        if policy.strategy == "merge":
            if len(row["payload"]) + len(msgspec.json.encode(payload)) > 1_048_576:
                row = None
            else:
                payload["events"] = previous["events"] + payload["events"]
                if expiry is not None:
                    expiry = min(expiry, row["expires_at"])
        if row:
            count += previous["event_count"]
            if policy.strategy != "debounce":
                due = row["available_at"]
    if count >= policy.max_events or (expiry is not None and due >= expiry):
        due = now
    payload["event_count"] = count
    return replace(
        item,
        delivery_id=row["delivery_id"] if row else item.delivery_id,
        available_at=due,
        expires_at=expiry,
        payload=payload,
    )
