"""Optional autonomy tools bound to one trusted ``AgentService`` thread.

The module has no import-time side effects. A trusted host explicitly opts in by
calling :func:`autonomy_tools` with a fixed thread ID, an allowlist of MCP
servers/events, and bounded limits, then passing the returned async callables
to an Agent. Model input can choose only allowlisted subscriptions and bounded
schedules for that one thread; it cannot switch threads or event sources.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import Awaitable, Callable, Collection, Mapping
from time import time
from typing import Any

from msgflux.runtime._loop import _await_on_loop
from msgflux.runtime.service.delivery import parse_schedule

_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_MAX_TEXT = 128
_MAX_SCHEDULE_TEXT = 64
_MAX_LIST_PREVIEW = 240
_HARD_LIMIT = 1_000_000

AutonomyTool = Callable[..., Awaitable[dict[str, Any]]]


def _finite_number(
    value: Any,
    label: str,
    *,
    minimum: float = 0.0,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"`{label}` must be a number")
    result = float(value)
    if not math.isfinite(result) or result < minimum:
        raise ValueError(f"`{label}` must be finite and >= {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"`{label}` must be <= {maximum}")
    return result


def _bound_int(value: Any, label: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"`{label}` must be an integer")
    if not minimum <= value <= maximum:
        raise ValueError(f"`{label}` must be between {minimum} and {maximum}")
    return value


def _text(value: Any, label: str, *, maximum: int = _MAX_TEXT) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"`{label}` must be a non-empty string")
    if len(value) > maximum:
        raise ValueError(f"`{label}` must be at most {maximum} characters")
    if _CONTROL.search(value):
        raise ValueError(f"`{label}` contains control characters")
    return value


def _identifier(value: Any, label: str) -> str:
    value = _text(value, label, maximum=256)
    if any(character.isspace() for character in value):
        raise ValueError(f"`{label}` must not contain whitespace")
    return value


def _json_object(value: Any, label: str, *, maximum: int) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise TypeError(f"`{label}` must be a dictionary or None")
    try:
        encoded = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"`{label}` must contain JSON-serializable values") from error
    if len(encoded) > maximum:
        raise ValueError(f"`{label}` must encode to at most {maximum} characters")
    decoded = json.loads(encoded)
    if not isinstance(decoded, dict):
        raise ValueError(f"`{label}` must be a JSON object")
    return decoded


def _field(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(name, default)
    return getattr(item, name, default)


def _preview(value: Any, limit: int = _MAX_LIST_PREVIEW) -> str:
    if value is None:
        return ""
    text = str(value)
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _normalize_servers(
    servers: Mapping[str, Collection[str]] | Collection[str],
    events: Collection[str] | None,
) -> dict[str, frozenset[str]]:
    if isinstance(servers, (str, bytes)):
        raise TypeError("`servers` must be a server collection or mapping")
    if isinstance(servers, Mapping):
        if events is not None:
            raise ValueError("`events` must be omitted when `servers` is a mapping")
        items = servers.items()
    else:
        if isinstance(events, (str, bytes)) or events is None:
            raise ValueError(
                "`events` must be a collection when `servers` is a collection"
            )
        event_set = frozenset(_identifier(event, "event") for event in events)
        if not event_set:
            raise ValueError("`events` allowlist must not be empty")
        return {_identifier(server, "server"): event_set for server in servers}
    result: dict[str, frozenset[str]] = {}
    for server, allowed in items:
        server_name = _identifier(server, "server")
        if isinstance(allowed, (str, bytes)) or not isinstance(allowed, Collection):
            raise TypeError("each server allowlist must be an event collection")
        allowed_events = frozenset(_identifier(event, "event") for event in allowed)
        if not allowed_events:
            raise ValueError(f"server `{server_name}` must allow at least one event")
        if server_name in result:
            raise ValueError(f"duplicate server allowlist entry `{server_name}`")
        result[server_name] = allowed_events
    return result


def autonomy_tools(  # noqa: C901
    service: Any,
    thread_id: str,
    *,
    servers: Mapping[str, Collection[str]] | Collection[str],
    events: Collection[str] | None = None,
    loop: asyncio.AbstractEventLoop | None = None,
    max_content_chars: int = 4000,
    max_arguments_chars: int = 8192,
    max_subscriptions: int = 8,
    max_schedules: int = 8,
    max_subscription_ttl: float = 7 * 24 * 3600,
    max_schedule_delay: float = 7 * 24 * 3600,
    max_list_items: int = 16,
) -> tuple[AutonomyTool, ...]:
    """Build optional, bounded autonomy tools for one fixed service thread.

    ``servers`` is either a mapping of allowed server names to allowed event
    names, or a collection of server names paired with a global ``events``
    collection. The host must call this from the service's running event loop
    (or pass that loop explicitly) and explicitly include the returned tools in
    the Agent's tool list. Subscriptions always use the built-in ``mcp`` event
    source and always target ``thread_id``.
    """
    thread_id = _identifier(thread_id, "thread_id")
    allowlist = _normalize_servers(servers, events)
    for method in ("subscribe_thread", "schedule_thread"):
        if not callable(getattr(service, method, None)):
            raise TypeError(f"service must expose async `{method}`")

    if loop is None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError as error:
            raise RuntimeError(
                "autonomy_tools must be created on the service event loop"
            ) from error
    elif not isinstance(loop, asyncio.AbstractEventLoop):
        raise TypeError("`loop` must be an asyncio event loop")
    if loop.is_closed():
        raise RuntimeError("service event loop is closed")

    max_content_chars = _bound_int(
        max_content_chars, "max_content_chars", minimum=1, maximum=_HARD_LIMIT
    )
    max_arguments_chars = _bound_int(
        max_arguments_chars, "max_arguments_chars", minimum=1, maximum=_HARD_LIMIT
    )
    max_subscriptions = _bound_int(
        max_subscriptions, "max_subscriptions", minimum=1, maximum=10_000
    )
    max_schedules = _bound_int(
        max_schedules, "max_schedules", minimum=1, maximum=10_000
    )
    max_list_items = _bound_int(
        max_list_items, "max_list_items", minimum=1, maximum=100
    )
    max_subscription_ttl = _finite_number(
        max_subscription_ttl,
        "max_subscription_ttl",
        minimum=1e-6,
        maximum=365 * 24 * 3600,
    )
    max_schedule_delay = _finite_number(
        max_schedule_delay,
        "max_schedule_delay",
        minimum=1e-6,
        maximum=365 * 24 * 3600,
    )

    async def call(method_name: str, *args: Any, **kwargs: Any) -> Any:
        method = getattr(service, method_name, None)
        if not callable(method):
            raise RuntimeError(f"service does not support `{method_name}`")

        async def invoke():
            # Check and create on the owner loop in the same turn. Crossing
            # loops twice would allow simultaneous workers to exceed the cap.
            if method_name == "schedule_thread":
                pending = await service.list_schedules(thread_id)
                if len(pending) >= max_schedules:
                    raise ValueError("thread schedule limit reached")
            elif method_name == "subscribe_thread":
                active = await service.list_thread_subscriptions(thread_id)
                if len(active) >= max_subscriptions:
                    raise ValueError("thread subscription limit reached")
            return await method(*args, **kwargs)

        return await _await_on_loop(loop, invoke)

    async def list_items(method_name: str) -> tuple[Any, ...]:
        result = await call(method_name, thread_id)
        return tuple(result or ())

    def subscription_view(item: Any) -> dict[str, Any]:
        return {
            "subscription_id": _field(item, "subscription_id"),
            "thread_id": _field(item, "thread_id", thread_id),
            "server": _field(item, "server"),
            "event": _field(item, "event"),
            "source": _field(item, "source", "mcp"),
            "status": _field(item, "status", "active"),
            "once": bool(_field(item, "once", False)),
            "expires_at": _field(item, "expires_at"),
            "event_ttl": _field(item, "event_ttl"),
            "min_interval": _field(item, "min_interval", 0.0),
        }

    def schedule_view(item: Any, *, include_preview: bool = True) -> dict[str, Any]:
        result = {
            "delivery_id": _field(item, "delivery_id"),
            "thread_id": _field(item, "thread_id", thread_id),
            "source": _field(item, "source"),
            "status": _field(item, "status"),
            "available_at": _field(item, "available_at"),
            "expires_at": _field(item, "expires_at"),
        }
        if include_preview:
            result["content_preview"] = _preview(_field(item, "content"))
        return result

    def check_thread(item: Any) -> None:
        returned = _field(item, "thread_id", thread_id)
        if returned != thread_id:
            raise RuntimeError("service returned a result for a different thread")

    async def subscribe_thread(
        server: str,
        event: str,
        arguments: dict[str, Any] | None = None,
        filters: dict[str, Any] | None = None,
        once: bool = False,  # noqa: FBT001, FBT002
        expires_in: float | None = None,
        event_ttl: float | None = None,
        min_interval: float = 0.0,
    ) -> dict[str, Any]:
        """Subscribe this fixed thread to one allowlisted external event.

        Use ``once=True`` for a single delivery. ``expires_in`` bounds how long
        the listener stays active, ``event_ttl`` discards stale events, and
        ``min_interval`` limits delivery frequency. Returns a bounded handle
        that can be passed to ``unsubscribe_thread``.
        """
        server = _identifier(server, "server")
        event = _identifier(event, "event")
        allowed_events = allowlist.get(server)
        if allowed_events is None or event not in allowed_events:
            raise ValueError("server/event is not allowlisted for this thread")
        if not isinstance(once, bool):
            raise TypeError("`once` must be a boolean")
        arguments = _json_object(arguments, "arguments", maximum=max_arguments_chars)
        filters = _json_object(filters, "filters", maximum=max_arguments_chars)
        if arguments is not None and filters is not None:
            combined = len(json.dumps(arguments)) + len(json.dumps(filters))
            if combined > max_arguments_chars:
                raise ValueError(
                    "`arguments` and `filters` together exceed the size limit"
                )
        expires_at = time() + max_subscription_ttl
        if expires_in is not None:
            expires_in = _finite_number(
                expires_in,
                "expires_in",
                minimum=1e-6,
                maximum=max_subscription_ttl,
            )
            expires_at = time() + expires_in
        if event_ttl is not None:
            event_ttl = _finite_number(
                event_ttl,
                "event_ttl",
                minimum=1e-6,
                maximum=max_subscription_ttl,
            )
        min_interval = _finite_number(
            min_interval,
            "min_interval",
            minimum=0.0,
            maximum=max_subscription_ttl,
        )
        result = await call(
            "subscribe_thread",
            thread_id,
            server=server,
            event=event,
            source="mcp",
            arguments=arguments,
            filters=filters,
            once=once,
            expires_at=expires_at,
            event_ttl=event_ttl,
            min_interval=min_interval,
        )
        check_thread(result)
        return subscription_view(result)

    async def schedule_thread(content: str, schedule: str) -> dict[str, Any]:
        """Schedule one bounded follow-up message for this fixed thread.

        ``schedule`` is a positive duration (such as ``10m`` or ``2h``) or a
        future ISO timestamp with an explicit timezone. Returns the persisted
        schedule handle, which can be passed to ``cancel_schedule``.
        """
        if not isinstance(content, str):
            raise TypeError("`content` must be a string")
        if not content.strip():
            raise ValueError("`content` must be a non-empty string")
        if len(content) > max_content_chars:
            raise ValueError(
                f"`content` must be at most {max_content_chars} characters"
            )
        if _CONTROL.search(content):
            raise ValueError("`content` contains control characters")
        schedule = _text(schedule, "schedule", maximum=_MAX_SCHEDULE_TEXT)
        if parse_schedule(schedule) - time() > max_schedule_delay:
            raise ValueError("Schedule exceeds the configured horizon")
        result = await call("schedule_thread", thread_id, content, schedule)
        check_thread(result)
        return schedule_view(result)

    tools: list[AutonomyTool] = [schedule_thread]
    if allowlist:
        tools.append(subscribe_thread)

    if (
        allowlist
        and callable(getattr(service, "list_thread_subscriptions", None))
        and callable(getattr(service, "unsubscribe_thread", None))
    ):

        async def list_subscriptions() -> dict[str, Any]:
            """List bounded subscriptions for this fixed thread."""
            items = await list_items("list_thread_subscriptions")
            return {
                "thread_id": thread_id,
                "subscriptions": [
                    subscription_view(item) for item in items[:max_list_items]
                ],
                "truncated": len(items) > max_list_items,
            }

        async def unsubscribe_thread(subscription_id: str) -> dict[str, Any]:
            """Stop one subscription on this fixed thread by its handle ID."""
            subscription_id = _identifier(subscription_id, "subscription_id")
            await call("unsubscribe_thread", thread_id, subscription_id)
            return {
                "thread_id": thread_id,
                "subscription_id": subscription_id,
                "status": "unsubscribed",
            }

        tools.extend((list_subscriptions, unsubscribe_thread))

    if callable(getattr(service, "list_schedules", None)) and callable(
        getattr(service, "cancel_schedule", None)
    ):

        async def list_schedules() -> dict[str, Any]:
            """List bounded pending schedules for this fixed thread."""
            items = await list_items("list_schedules")
            return {
                "thread_id": thread_id,
                "schedules": [schedule_view(item) for item in items[:max_list_items]],
                "truncated": len(items) > max_list_items,
            }

        async def cancel_schedule(delivery_id: str) -> dict[str, Any]:
            """Cancel one pending schedule on this fixed thread by its handle ID."""
            delivery_id = _identifier(delivery_id, "delivery_id")
            result = await call("cancel_schedule", thread_id, delivery_id)
            check_thread(result)
            return schedule_view(result, include_preview=False)

        tools.extend((list_schedules, cancel_schedule))

    return tuple(tools)


build_autonomy_tools = autonomy_tools

__all__ = ["AutonomyTool", "autonomy_tools", "build_autonomy_tools"]
