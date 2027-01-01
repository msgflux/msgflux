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
        """SELECT delivery_id, available_at, expires_at, payload, merge_bytes
        FROM service_deliveries
        WHERE delivery_id=(SELECT delivery_id FROM service_event_members
        WHERE thread_id=? AND subscription_id=? ORDER BY rowid DESC LIMIT 1)
        AND status='pending' AND attempts=0 AND available_at>?""",
        (item.thread_id, sid, now),
    ).fetchone()
    payload = dict(item.payload)
    body = None
    merge_bytes = None
    due = now + policy.seconds
    expiry = item.expires_at
    count = 1
    if policy.strategy == "merge":
        member = {k: payload.pop(k) for k in ("event_id", "timestamp", "data")}
        body = msgspec.json.encode(member)
        payload["events"] = []
        merge_bytes = len(body)
        if row:
            # Preserve the original conservative cutoff. The journal stores
            # only the header and the byte length of the missing array contents.
            previous_size = len(row["payload"]) + (row["merge_bytes"] or 0)
            if (
                previous_size + len(msgspec.json.encode(payload)) + len(body)
                > 1_048_576
            ):
                row = None
    if row:
        previous = msgspec.json.decode(row["payload"])
        # Direct journal callers may reuse a subscription across policies.
        # Never overwrite a pending array with a single event or vice versa.
        row = row if ("events" in previous) == (body is not None) else None
    if row:
        count += previous["event_count"]
        if body is not None:
            # An in-flight pre-upgrade window keeps its inline prefix.
            payload["events"] = previous["events"]
            merge_bytes += (row["merge_bytes"] or 0) + 1
            prior_expiry = row["expires_at"]
            if prior_expiry is not None:
                expiry = prior_expiry if expiry is None else min(expiry, prior_expiry)
        if policy.strategy != "debounce":
            due = row["available_at"]
    if count >= policy.max_events or (expiry is not None and due >= expiry):
        due = now
    payload["event_count"] = count
    batch = replace(
        item,
        delivery_id=row["delivery_id"] if row else item.delivery_id,
        available_at=due,
        expires_at=expiry,
        payload=payload,
    )
    return batch, body, merge_bytes
