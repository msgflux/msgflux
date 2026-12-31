"""Command line entry point for the local AgentService daemon."""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import sys
from pathlib import Path
from typing import Sequence

import msgspec

from msgflux._private.event_loop import new_event_loop
from msgflux.runtime.service.activity import (
    validate_tool_call_limit,
)
from msgflux.runtime.service.delivery import validate_delivery_limit
from msgflux.utils.errors import exception_message
from msgflux.utils.msgspec import msgspec_dumps


def _help_for(resource: str, text: str, *resources: str) -> str:
    return text if resource in resources else argparse.SUPPRESS


def _parser(resource: str = "service") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"msgflux {resource}",
        description={
            "service": "Run, inspect, or restart a local authenticated AgentService.",
            "agents": (
                "List agents, inspect defaults, or manage event subscriptions. "
                "Use 'agents add --help' or 'agents mcp --help' for offline edits."
            ),
            "threads": (
                "List, watch, steer, interrupt, subscribe, delete, or read "
                "thread results."
            ),
            "runs": "List runs, inspect recovery, resume, or read final results.",
            "deliveries": "List, inspect, or retry durable service deliveries.",
        }[resource],
    )
    actions = {
        "service": ("serve", "restart", "status", "stop", "down", "inspect", "init"),
        "runs": ("inspect", "resume", "ls", "result", "activity"),
        "threads": (
            "ls",
            "watch",
            "steer",
            "interrupt",
            "stop",
            "result",
            "delete",
            "schedules-list",
            "schedules-cancel",
            "subscribe",
            "subscriptions",
            "unsubscribe",
        ),
        "agents": (
            "ls",
            "inspect",
            "status",
            "activity",
            "subscribe",
            "subscriptions",
            "unsubscribe",
        ),
        "deliveries": ("list", "inspect", "retry"),
    }
    parser.add_argument(
        "action", nargs="?", choices=actions[resource], default=actions[resource][0]
    )
    parser.set_defaults(
        resource=resource,
        agent_id=None,
        thread_id=None,
        run_id=None,
        delivery_id=None,
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="JSON output for operation commands",
    )
    if resource == "deliveries":
        parser.add_argument("delivery_id", nargs="?", help="delivery ID")
    else:
        parser.add_argument(
            "agent_id" if resource == "agents" else "thread_id",
            nargs="?",
            help="agent ID"
            if resource == "agents"
            else _help_for(resource, "thread ID", "runs", "threads"),
        )
    parser.add_argument("run_id", nargs="?", help=_help_for(resource, "run ID", "runs"))
    parser.add_argument(
        "--stop-timeout",
        type=float,
        help=_help_for(resource, "graceful shutdown deadline in seconds", "service"),
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help=_help_for(
            resource,
            "wait for the selected run to leave accepted/running state (result only)",
            "runs",
            "threads",
        ),
    )
    parser.add_argument(
        "--wait-timeout",
        type=float,
        metavar="SECONDS",
        help=_help_for(
            resource,
            "bound --wait in seconds; observation then stops without aborting "
            "the agent (result only)",
            "runs",
            "threads",
        ),
    )
    parser.add_argument(
        "--tools",
        action="store_true",
        help=_help_for(
            resource,
            "show recent tool calls and bounded argument previews (activity)",
            "runs",
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        help=_help_for(
            resource,
            "recent tool calls to show with --tools (defaults to server setting: 10)",
            "runs",
        )
        if resource == "runs"
        else _help_for(
            resource,
            "maximum entries to return (1-200; defaults to 50)",
            "deliveries",
            "agents",
        ),
    )
    parser.add_argument(
        "--failed",
        action="store_true",
        help=_help_for(
            resource,
            "list only failed deliveries",
            "deliveries",
        ),
    )
    parser.add_argument(
        "--active",
        action="store_true",
        help=_help_for(
            resource, "list only active resources", "runs", "agents", "threads"
        ),
    )
    parser.add_argument(
        "--agent",
        help=_help_for(resource, "filter active runs by registered agent ID", "runs"),
    )
    parser.add_argument(
        "-m",
        "--message",
        help=_help_for(resource, "message for the active run (steer only)", "threads"),
    )
    parser.add_argument(
        "--schedule",
        help=_help_for(
            resource,
            "schedule steering after a delay such as 10m or an ISO timestamp",
            "threads",
        ),
    )
    parser.add_argument(
        "--server",
        help=_help_for(
            resource,
            "registered server (required for MCP, defaults to other source aliases)",
            "threads",
            "agents",
        ),
    )
    parser.add_argument(
        "--event",
        help=_help_for(
            resource, "remote event name (subscribe only)", "threads", "agents"
        ),
    )
    parser.add_argument(
        "--source",
        help=_help_for(
            resource,
            "event source label (subscribe only; defaults to mcp)",
            "threads",
            "agents",
        ),
    )
    parser.add_argument(
        "--arguments",
        help=_help_for(
            resource,
            "JSON object of subscription arguments (subscribe only)",
            "threads",
            "agents",
        ),
    )
    parser.add_argument(
        "--coalesce",
        help=_help_for(
            resource, "JSON event window policy (subscribe only)", "threads", "agents"
        ),
    )
    parser.add_argument(
        "--filters",
        help=_help_for(
            resource,
            "JSON object of event filters (subscribe only)",
            "threads",
            "agents",
        ),
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help=_help_for(
            resource,
            "remove the subscription after one delivery (subscribe only)",
            "threads",
            "agents",
        ),
    )
    parser.add_argument(
        "--expires-at",
        type=float,
        metavar="UNIX_SECONDS",
        help=_help_for(
            resource,
            "absolute expiry as UNIX seconds (subscribe only)",
            "threads",
            "agents",
        ),
    )
    parser.add_argument(
        "--event-ttl",
        type=float,
        metavar="SECONDS",
        help=_help_for(
            resource,
            "lifetime of delivered events in seconds (subscribe only)",
            "threads",
            "agents",
        ),
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        metavar="SECONDS",
        help=_help_for(
            resource,
            "minimum delivery interval in seconds (subscribe only)",
            "threads",
            "agents",
        ),
    )
    parser.add_argument(
        "--subscription-id",
        help=_help_for(
            resource,
            "subscription ID (unsubscribe only)",
            "threads",
            "agents",
        ),
    )
    parser.add_argument(
        "--routing",
        choices=("inbox", "conversation"),
        help=_help_for(
            resource,
            "agent event destination: inbox or conversation "
            "(subscribe only; defaults to inbox)",
            "agents",
        ),
    )
    parser.add_argument(
        "--conversation-key",
        help=_help_for(
            resource,
            "event data dot path selecting the conversation "
            "(subscribe only; defaults to data.thread)",
            "agents",
        ),
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--factory",
        help=_help_for(
            resource,
            "trusted factory as module:attribute; it receives runtime_dir",
            "service",
        ),
    )
    source.add_argument(
        "--config",
        type=Path,
        help=_help_for(resource, "TOML service manifest", "service"),
    )
    parser.add_argument(
        "--restart-timeout",
        type=float,
        help=_help_for(
            resource,
            "maximum seconds to wait for graceful restart and replacement startup",
            "service",
        ),
    )
    parser.add_argument(
        "--runtime-dir",
        type=Path,
        help="owner-only directory for daemon metadata and local runtime state",
    )
    parser.add_argument(
        "--cwd",
        type=Path,
        help=_help_for(
            resource,
            "working directory used to import the factory and resolve its files",
            "service",
        ),
    )
    parser.add_argument(
        "--model",
        help=_help_for(
            resource,
            "provider/model-id to set in a newly initialized config (init only)",
            "service",
        ),
    )
    return parser


def _initialize_config(args: argparse.Namespace) -> None:
    if args.factory is not None:
        raise SystemExit("init accepts --config, not --factory")
    from msgflux.runtime.service.local.manifest import (  # noqa: PLC0415
        default_service_config_path,
        initialize_service_config,
    )

    config = args.config or default_service_config_path()
    if args.config is not None and not config.is_absolute():
        base = args.cwd.expanduser().resolve() if args.cwd is not None else Path.cwd()
        config = base / config
    path = initialize_service_config(config, model=args.model)
    sys.stdout.write(f"Initialized service config at {path}\n")


def _show_status(args: argparse.Namespace) -> None:
    if any(
        value is not None
        for value in (args.factory, args.config, args.cwd, args.restart_timeout)
    ):
        raise SystemExit("status accepts only --runtime-dir and --json")
    from msgflux.runtime.service.local import inspect_local_service  # noqa: PLC0415

    result = asyncio.run(inspect_local_service(runtime_dir=args.runtime_dir))
    if args.json:
        sys.stdout.write(msgspec_dumps(result) + "\n")
    elif result.status == "running":
        sys.stdout.write(f"AgentService running at {result.url} (PID {result.pid})\n")
    else:
        sys.stdout.write(
            f"AgentService {result.status}; runtime: {result.runtime_dir}\n"
        )
    if result.status != "running":
        raise SystemExit(1)


def _normalize_threads_schedules(argv, resource: str):
    if resource != "threads":
        return argv
    values = list(argv)
    options_with_values = {
        "--stop-timeout",
        "--wait-timeout",
        "--limit",
        "--agent",
        "-m",
        "--message",
        "--schedule",
        "--factory",
        "--config",
        "--restart-timeout",
        "--runtime-dir",
        "--cwd",
        "--model",
    }
    skip_next = False
    for index, value in enumerate(values):
        if skip_next:
            skip_next = False
            continue
        if value in options_with_values:
            skip_next = True
            continue
        if value.startswith("-"):
            continue
        if value == "schedules":
            if len(values) <= index + 1 or values[index + 1] not in {
                "list",
                "cancel",
            }:
                raise SystemExit("threads schedules requires list or cancel")
            return [
                *values[:index],
                f"schedules-{values[index + 1]}",
                *values[index + 2 :],
            ]
        break
    return values


def _validate_options(args: argparse.Namespace) -> None:
    if args.json and args.action not in {
        "status",
        "stop",
        "down",
        "delete",
        "inspect",
        "resume",
        "interrupt",
        "watch",
        "steer",
        "result",
        "activity",
        "ls",
        "schedules-list",
        "schedules-cancel",
        "subscribe",
        "subscriptions",
        "unsubscribe",
        "list",
        "retry",
    }:
        raise SystemExit(
            "--json is only accepted with operation and observation commands"
        )
    if args.model is not None and args.action != "init":
        raise SystemExit("--model is only accepted with the init action")

    _validate_activity_options(args)
    _validate_delivery_options(args)
    _validate_result_wait(args)
    _validate_schedule(args)
    _normalize_scheduled_steer(args)
    _validate_target(args)
    _validate_message(args)
    _validate_subscription_options(args)
    if args.agent is not None and not (args.resource == "runs" and args.action == "ls"):
        raise SystemExit("--agent is only accepted with runs ls")
    if args.active and not (
        args.resource in {"runs", "agents", "threads"} and args.action == "ls"
    ):
        raise SystemExit(
            "--active is only accepted with runs ls, agents ls or threads ls"
        )

    if args.stop_timeout is not None and not (
        args.resource == "service" and args.action in {"stop", "down"}
    ):
        raise SystemExit("--stop-timeout is only accepted with service stop")
    if (
        args.resource != "service" or args.action in {"stop", "down", "inspect"}
    ) and any(
        value is not None
        for value in (args.factory, args.config, args.cwd, args.restart_timeout)
    ):
        raise SystemExit(
            f"{args.action} does not accept factory, config, cwd or restart timeout"
        )


def _validate_activity_options(args):
    if args.tools and not (args.resource == "runs" and args.action == "activity"):
        raise SystemExit("--tools is only accepted with runs activity")
    if args.limit is not None:
        if (args.resource == "deliveries" and args.action == "list") or (
            args.resource == "agents" and args.action == "activity"
        ):
            _delivery_limit(args)
            return
        if args.resource == "deliveries":
            raise SystemExit("--limit is only accepted with deliveries list")
        if not args.tools:
            raise SystemExit("--limit requires runs activity --tools")
        try:
            validate_tool_call_limit(args.limit)
        except ValueError as error:
            raise SystemExit(str(error)) from error


def _validate_delivery_options(args):
    if args.failed and not (args.resource == "deliveries" and args.action == "list"):
        raise SystemExit("--failed is only accepted with deliveries list")


def _delivery_limit(args):
    limit = getattr(args, "limit", None)
    if limit is None:
        return 50

    try:
        validate_delivery_limit(limit)
    except ValueError as error:
        raise SystemExit(f"--{error}") from error
    return limit


def _validate_schedule(args: argparse.Namespace) -> None:
    if args.schedule is None:
        return
    if not (args.resource == "threads" and args.action == "steer"):
        raise SystemExit("--schedule is only accepted with threads steer")
    if not args.schedule.strip():
        raise SystemExit("--schedule must be a non-empty delay or ISO timestamp")


def _normalize_scheduled_steer(args: argparse.Namespace) -> None:
    if (
        args.resource == "threads"
        and args.action == "steer"
        and args.schedule is not None
        and args.message is None
        and args.run_id is not None
    ):
        args.message = args.run_id
        args.run_id = None


def _validate_message(args: argparse.Namespace) -> None:
    if args.resource == "threads" and args.action == "steer":
        if args.message is None or not args.message.strip():
            raise SystemExit("threads steer requires a non-empty --message")
    elif args.message is not None:
        raise SystemExit("--message is only accepted with threads steer")


def _parse_json_object_option(value: str | None, flag: str):
    if value is None:
        return None
    try:
        parsed = msgspec.json.decode(value)
    except msgspec.DecodeError as error:
        raise SystemExit(f"{flag} must be valid JSON: {error}") from error
    if not isinstance(parsed, dict):
        raise SystemExit(f"{flag} must be a JSON object")
    return parsed


def _validate_subscribe_request(args: argparse.Namespace) -> None:
    resource = args.resource
    if args.server is None and args.source not in (None, "mcp"):
        args.server = args.source
    if args.server is None or not args.server.strip():
        raise SystemExit(f"{resource} subscribe requires a non-empty --server")
    if args.event is None or not args.event.strip():
        raise SystemExit(f"{resource} subscribe requires a non-empty --event")
    if args.source is not None and not args.source.strip():
        raise SystemExit("--source must be a non-empty string")
    if args.conversation_key is not None and not args.conversation_key.strip():
        raise SystemExit("--conversation-key must be a non-empty string")
    args.arguments = _parse_json_object_option(args.arguments, "--arguments")
    args.coalesce = _parse_json_object_option(args.coalesce, "--coalesce")
    args.filters = _parse_json_object_option(args.filters, "--filters")
    for flag, value in (
        ("--expires-at", args.expires_at),
        ("--event-ttl", args.event_ttl),
        ("--min-interval", args.min_interval),
    ):
        if value is not None and not math.isfinite(value):
            raise SystemExit(f"{flag} must be a finite number")
    if args.event_ttl is not None and args.event_ttl <= 0:
        raise SystemExit("--event-ttl must be positive")
    if args.min_interval is not None and args.min_interval < 0:
        raise SystemExit("--min-interval must be non-negative")


def _validate_subscription_options(args: argparse.Namespace) -> None:
    resource = args.resource
    subscribe = resource in {"agents", "threads"} and args.action == "subscribe"
    unsubscribe = resource in {"agents", "threads"} and args.action == "unsubscribe"
    subscribe_options = {
        "--server": args.server,
        "--event": args.event,
        "--source": args.source,
        "--arguments": args.arguments,
        "--filters": args.filters,
        "--coalesce": args.coalesce,
        "--once": True if args.once else None,
        "--expires-at": args.expires_at,
        "--event-ttl": args.event_ttl,
        "--min-interval": args.min_interval,
    }
    if not subscribe:
        for flag, value in subscribe_options.items():
            if value is not None:
                raise SystemExit(f"{flag} is only accepted with {resource} subscribe")
    else:
        _validate_subscribe_request(args)

    agent_subscribe = resource == "agents" and args.action == "subscribe"
    for flag, value in (
        ("--routing", args.routing),
        ("--conversation-key", args.conversation_key),
    ):
        if value is not None and not agent_subscribe:
            raise SystemExit(f"{flag} is only accepted with agents subscribe")

    if args.subscription_id is not None and not unsubscribe:
        raise SystemExit(
            f"--subscription-id is only accepted with {resource} unsubscribe"
        )
    if unsubscribe and (
        args.subscription_id is None or not args.subscription_id.strip()
    ):
        raise SystemExit(
            f"{resource} unsubscribe requires a non-empty --subscription-id"
        )


def _validate_result_wait(args: argparse.Namespace) -> None:
    if args.wait and not (
        args.resource in {"runs", "threads"} and args.action == "result"
    ):
        raise SystemExit("--wait is only accepted with threads result or runs result")
    if args.wait_timeout is not None:
        if not args.wait:
            raise SystemExit("--wait-timeout is only accepted with --wait")
        if not math.isfinite(args.wait_timeout) or args.wait_timeout <= 0:
            raise SystemExit("--wait-timeout must be a finite positive number")


def _validate_listing_target(args: argparse.Namespace) -> None:
    if args.resource == "runs":
        if not args.active:
            raise SystemExit("runs ls requires --active")
        if args.run_id is not None:
            raise SystemExit("runs ls accepts at most one THREAD_ID")
    elif any(
        value is not None for value in (args.agent_id, args.thread_id, args.run_id)
    ):
        raise SystemExit(f"{args.resource} ls does not accept thread or run IDs")


def _validate_schedule_target(args: argparse.Namespace) -> bool:
    if args.action == "schedules-list":
        if args.thread_id is None or args.run_id is not None:
            raise SystemExit("threads schedules list requires exactly one THREAD_ID")
        return True
    if args.action == "schedules-cancel":
        if args.thread_id is None or args.run_id is None:
            raise SystemExit(
                "threads schedules cancel requires THREAD_ID and DELIVERY_ID"
            )
        return True
    return False


def _validate_agents_target(args: argparse.Namespace) -> None:
    if args.action == "status":
        if args.agent_id is not None or args.run_id is not None:
            raise SystemExit("agents status does not accept an AGENT_ID")
    elif args.agent_id is None or args.run_id is not None:
        raise SystemExit(f"agents {args.action} requires exactly one AGENT_ID")


def _validate_deliveries_target(args: argparse.Namespace) -> None:
    if args.action == "list":
        if args.delivery_id is not None or args.run_id is not None:
            raise SystemExit("deliveries list does not accept a DELIVERY_ID")
    elif args.delivery_id is None or args.run_id is not None:
        raise SystemExit(f"deliveries {args.action} requires exactly one DELIVERY_ID")


def _validate_target(args: argparse.Namespace) -> None:
    if _validate_schedule_target(args):
        return
    if args.action == "ls":
        _validate_listing_target(args)
    elif args.resource == "agents":
        _validate_agents_target(args)
    elif args.resource == "deliveries":
        _validate_deliveries_target(args)
    elif args.resource == "runs":
        if args.thread_id is None or args.run_id is None:
            raise SystemExit(f"{args.action} requires THREAD_ID and RUN_ID")
    elif args.resource == "threads":
        if args.thread_id is None or args.run_id is not None:
            raise SystemExit(f"{args.action} requires exactly one THREAD_ID")
    elif args.thread_id is not None or args.run_id is not None:
        raise SystemExit("THREAD_ID and RUN_ID require msgflux runs or threads")


async def _stop(args) -> None:
    from msgflux.runtime.service.local import stop_local_service  # noqa: PLC0415

    try:
        result = await stop_local_service(
            runtime_dir=args.runtime_dir,
            stop_timeout=args.stop_timeout if args.stop_timeout is not None else 30,
        )
    except TimeoutError as error:
        raise TimeoutError(
            "Graceful shutdown deadline exceeded; the service may still be closing"
        ) from error
    sys.stdout.write(
        msgspec_dumps(result) + "\n" if args.json else "AgentService stopped.\n"
    )


async def _inspect_service(args) -> None:
    from msgflux.runtime.service.http.client import AgentServiceClient  # noqa: PLC0415
    from msgflux.runtime.service.local import inspect_local_service  # noqa: PLC0415
    from msgflux.runtime.service.local.files import read_record  # noqa: PLC0415

    status = await inspect_local_service(runtime_dir=args.runtime_dir)
    result = {
        "service": status,
        "factory": None,
        "config_path": None,
        "cwd": None,
        "http": None,
    }
    if status.status == "running":
        record = read_record(Path(status.runtime_dir))
        if record is None or record.instance_id != status.instance_id:
            raise RuntimeError("Local daemon identity changed during inspection")
        client = AgentServiceClient(record.url, token=record.token)
        try:
            inspection = await client.inspect_service()
            if inspection.instance_id != record.instance_id:
                raise RuntimeError("Local daemon identity changed during inspection")
            current = read_record(Path(status.runtime_dir))
            if current is None or current.instance_id != record.instance_id:
                raise RuntimeError("Local daemon identity changed during inspection")
            result.update(
                factory=record.factory,
                config_path=record.config_path,
                cwd=record.cwd,
                http=inspection.http,
            )
        finally:
            await client.aclose()
    if args.json:
        sys.stdout.write(msgspec_dumps(result) + "\n")
        return
    sys.stdout.write(f"AgentService {status.status}\nRuntime: {status.runtime_dir}\n")
    if status.status == "running":
        sys.stdout.write(
            f"Address: {status.url}\nPID: {status.pid}\n"
            f"Instance: {status.instance_id}\n"
        )
        sys.stdout.write(
            f"Source: {result['config_path'] or result['factory']}\n"
            f"Cwd: {result['cwd']}\n"
        )
        origins = result["http"].cors_allow_origins
        sys.stdout.write(f"CORS: {', '.join(origins) if origins else 'disabled'}\n")
        compression = "negotiated" if result["http"].compression else "disabled"
        sys.stdout.write(f"Compression: {compression}\n")


async def _run_operation(args) -> None:
    from msgflux.runtime.service.http.client import AgentServiceClient  # noqa: PLC0415
    from msgflux.runtime.service.local import inspect_local_service  # noqa: PLC0415
    from msgflux.runtime.service.local.files import read_record  # noqa: PLC0415

    status = await inspect_local_service(runtime_dir=args.runtime_dir)
    if status.status != "running":
        raise RuntimeError(
            f"AgentService is {status.status}; {args.action} requires an active service"
        )
    record = read_record(Path(status.runtime_dir))
    if record is None or record.instance_id != status.instance_id:
        raise RuntimeError("Local daemon identity changed during inspection")
    client = AgentServiceClient(record.url, token=record.token)
    try:
        health = await client.health()
        if health.instance_id != record.instance_id:
            raise RuntimeError("Local daemon identity changed during inspection")
        if args.action == "ls":
            from msgflux.runtime.service.local.listing import (  # noqa: PLC0415
                list_resources,
            )

            await list_resources(client, args)
            return
        operation = {
            "events": _events_operation,
            "deliveries": _deliveries_operation,
            "agents": _agents_operation,
        }.get(args.resource)
        if operation:
            await operation(client, args)
            return
        if args.action == "result":
            from msgflux.runtime.service.local.results import (  # noqa: PLC0415
                show_result,
            )

            await show_result(client, args)
            return
        if args.resource == "threads":
            await _thread_operation(client, args)
            return
        if args.action == "activity":
            result = await _read_activity(client, args)
        elif args.action == "resume":
            result = await client.resume_checkpoint(args.thread_id, args.run_id)
        else:
            result = await client.inspect_run(args.thread_id, args.run_id)
    finally:
        await client.aclose()
    _show_run_result(args, result)


async def _read_activity(client, args):
    if args.tools:
        return await client.run_tool_calls(
            args.thread_id,
            args.run_id,
            limit=args.limit,
        )
    return await client.run_activity(args.thread_id, args.run_id)


async def _thread_operation(client, args) -> None:
    if args.action == "watch":
        from msgflux.runtime.service.local.watch import (  # noqa: PLC0415
            watch_thread,
        )

        await watch_thread(client, args.thread_id, as_json=args.json)
    elif args.action == "steer":
        await _steer_thread(client, args)
    elif args.action == "schedules-list":
        await _list_schedules(client, args)
    elif args.action == "schedules-cancel":
        await _cancel_schedule(client, args)
    elif args.action == "delete":
        await client.delete_thread(args.thread_id)
        if args.json:
            sys.stdout.write(
                msgspec_dumps({"thread_id": args.thread_id, "status": "deleted"}) + "\n"
            )
        else:
            sys.stdout.write(f"Deleted thread {args.thread_id}.\n")
    elif args.action == "subscribe":
        await _subscribe_thread(client, args)
    elif args.action == "subscriptions":
        await _list_thread_subscriptions(client, args)
    elif args.action == "unsubscribe":
        await _unsubscribe_thread(client, args)
    else:
        await _interrupt_thread(client, args)


def _subscription_options(args) -> dict:
    return {
        "server": args.server,
        "event": args.event,
        "source": args.source if args.source is not None else "mcp",
        "arguments": args.arguments,
        "filters": args.filters,
        **({"coalesce": args.coalesce} if args.coalesce is not None else {}),
        "once": args.once,
        "expires_at": args.expires_at,
        "event_ttl": args.event_ttl,
        "min_interval": 0.0 if args.min_interval is None else args.min_interval,
    }


async def _subscribe_target(args, *, target_id: str, kind: str, subscribe) -> None:
    options = _subscription_options(args)
    if kind == "agent":
        options["routing"] = args.routing if args.routing is not None else "inbox"
        options["conversation_key"] = (
            args.conversation_key
            if args.conversation_key is not None
            else "data.thread"
        )
    subscription = await subscribe(target_id, **options)
    if args.json:
        sys.stdout.write(msgspec_dumps(subscription) + "\n")
        return
    sys.stdout.write(
        f"Subscribed {kind} {target_id} to {subscription.server} event "
        f"{subscription.event} (subscription_id={subscription.subscription_id}, "
        f"status={subscription.status}).\n"
    )


async def _list_target_subscriptions(
    args, *, target_id: str, kind: str, list_subscriptions
) -> None:
    subscriptions = await list_subscriptions(target_id)
    if args.json:
        sys.stdout.write(msgspec_dumps({"subscriptions": subscriptions}) + "\n")
        return
    if not subscriptions:
        sys.stdout.write(f"No {kind} subscriptions.\n")
        return
    for subscription in subscriptions:
        sys.stdout.write(
            f"{subscription.subscription_id} {subscription.status} "
            f"{subscription.server} {subscription.event} "
            f"source={subscription.source}\n"
        )


async def _unsubscribe_target(args, *, target_id: str, kind: str, unsubscribe) -> None:
    await unsubscribe(target_id, args.subscription_id)
    if args.json:
        sys.stdout.write(
            msgspec_dumps(
                {
                    f"{kind}_id": target_id,
                    "subscription_id": args.subscription_id,
                    "status": "unsubscribed",
                }
            )
            + "\n"
        )
        return
    sys.stdout.write(
        f"Unsubscribed {kind} {target_id} from subscription {args.subscription_id}.\n"
    )


async def _subscribe_thread(client, args) -> None:
    await _subscribe_target(
        args,
        target_id=args.thread_id,
        kind="thread",
        subscribe=client.subscribe_thread,
    )


async def _list_thread_subscriptions(client, args) -> None:
    await _list_target_subscriptions(
        args,
        target_id=args.thread_id,
        kind="thread",
        list_subscriptions=client.list_thread_subscriptions,
    )


async def _unsubscribe_thread(client, args) -> None:
    await _unsubscribe_target(
        args,
        target_id=args.thread_id,
        kind="thread",
        unsubscribe=client.unsubscribe_thread,
    )


async def _events_operation(client, args):
    from msgflux.runtime.service.local.listing import _write_listing  # noqa: PLC0415

    rows = [msgspec.to_builtins(row) for row in await client.event_source_status()]
    columns = (
        "source",
        "subscriptions",
        "active",
        "retrying",
        "suspended",
        "last_event",
    )
    _write_listing(
        "sources", rows, [(k, k.upper()) for k in columns], as_json=args.json
    )


async def _deliveries_operation(client, args) -> None:
    if args.action == "list":
        deliveries = await client.list_deliveries(
            failed=bool(getattr(args, "failed", False)),
            limit=_delivery_limit(args),
        )
        _write_deliveries("deliveries", deliveries, as_json=args.json)
    elif args.action == "inspect":
        _show_delivery(
            await client.inspect_delivery(args.delivery_id),
            as_json=args.json,
        )
    else:
        delivery = await client.retry_delivery(args.delivery_id)
        if args.json:
            sys.stdout.write(msgspec_dumps(delivery) + "\n")
        else:
            sys.stdout.write(
                f"Retried delivery {_human_value(delivery.delivery_id)} "
                f"(status={_human_value(delivery.status)}).\n"
            )


def _human_value(value) -> str:
    from msgflux._private.cli_output import escape_human_text  # noqa: PLC0415

    return escape_human_text(str(value))


def _write_deliveries(name, deliveries, *, as_json) -> None:
    from msgflux.runtime.service.local.listing import _write_listing  # noqa: PLC0415

    rows = [msgspec.to_builtins(delivery) for delivery in deliveries]
    _write_listing(
        name,
        rows,
        (
            ("delivery_id", "DELIVERY_ID"),
            ("thread_id", "THREAD_ID"),
            ("agent_id", "AGENT_ID"),
            ("source", "SOURCE"),
            ("status", "STATUS"),
            ("attempts", "ATTEMPTS"),
            ("available_at", "AVAILABLE_AT"),
            ("next_attempt", "NEXT_ATTEMPT"),
        ),
        as_json=as_json,
    )


def _show_delivery(delivery, *, as_json) -> None:
    if as_json:
        sys.stdout.write(msgspec_dumps(delivery) + "\n")
        return
    for attribute, label in (
        ("delivery_id", "Delivery"),
        ("thread_id", "Thread"),
        ("agent_id", "Agent"),
        ("source", "Source"),
        ("status", "Status"),
        ("attempts", "Attempts"),
        ("available_at", "Available at"),
        ("expires_at", "Expires at"),
        ("next_attempt", "Next attempt"),
        ("last_error", "Last error"),
        ("run_id", "Run"),
        ("updated_at", "Updated at"),
    ):
        value = getattr(delivery, attribute)
        text = "-" if value is None else _human_value(value)
        sys.stdout.write(f"{label}: {text}\n")


async def _agents_status(client, args) -> None:
    statuses = await client.agents_status()
    from msgflux.runtime.service.local.listing import _write_listing  # noqa: PLC0415

    rows = [msgspec.to_builtins(status) for status in statuses]
    _write_listing(
        "agents",
        rows,
        (
            ("agent_id", "AGENT"),
            ("active_runs", "ACTIVE_RUNS"),
            ("subscriptions", "SUBSCRIPTIONS"),
            ("retrying", "RETRYING"),
            ("pending", "PENDING"),
            ("dead_letters", "DEAD_LETTERS"),
            ("last_activity", "LAST_ACTIVITY"),
        ),
        as_json=args.json,
    )


async def _agent_activity(client, args) -> None:
    deliveries = await client.agent_activity(
        args.agent_id,
        limit=_delivery_limit(args),
    )
    _write_deliveries("deliveries", deliveries, as_json=args.json)


async def _agents_operation(client, args) -> None:
    if args.action == "status":
        await _agents_status(client, args)
        return
    if args.action == "activity":
        await _agent_activity(client, args)
        return
    if args.action in {"subscribe", "subscriptions", "unsubscribe"}:
        await _agent_subscription_operation(client, args)
        return
    from msgflux.runtime.service.local.agent_inspection import (  # noqa: PLC0415
        inspect_registered_agent,
    )

    await inspect_registered_agent(client, args)


async def _agent_subscription_operation(client, args) -> None:
    if args.action == "subscribe":
        await _subscribe_target(
            args,
            target_id=args.agent_id,
            kind="agent",
            subscribe=client.subscribe_agent,
        )
    elif args.action == "subscriptions":
        await _list_target_subscriptions(
            args,
            target_id=args.agent_id,
            kind="agent",
            list_subscriptions=client.list_agent_subscriptions,
        )
    else:
        await _unsubscribe_target(
            args,
            target_id=args.agent_id,
            kind="agent",
            unsubscribe=client.unsubscribe_agent,
        )


def _show_run_result(args, result) -> None:
    if args.json:
        sys.stdout.write(msgspec_dumps(result) + "\n")
        return
    if args.action == "resume":
        sys.stdout.write(f"Run {result.run_id}: {result.status}\n")
        return
    if args.action == "activity":
        if getattr(args, "tools", False):
            _show_tool_calls(result)
        else:
            _show_activity(result)
        return
    run_status = (
        result.receipt.status
        if result.receipt is not None
        else result.checkpoint_status
    )
    sys.stdout.write(f"Run {result.run_id}: {run_status or 'unknown'}\n")
    sys.stdout.write(
        f"Thread: {args.thread_id}\nCheckpoint: {result.checkpoint_status or 'none'}\n"
    )
    sys.stdout.write(
        f"Approvals: {result.approval_request_count}; "
        f"background tasks: {len(result.background_tasks)}\n"
    )
    if result.requires_quiescence:
        sys.stdout.write(
            "Recovery requires trusted-host confirmation of worker quiescence.\n"
        )
    for reason in result.reasons:
        sys.stdout.write(f"- {reason}\n")


def _show_tool_calls(result) -> None:
    sys.stdout.write(
        f"Run {result.run_id}: {result.status}\n"
        f"Thread: {result.thread_id}\nLocal worker: {result.local_worker}\n"
        f"Recent tool calls: {len(result.tool_calls)} (oldest first)\n"
    )
    for call in result.tool_calls:
        label = msgspec_dumps(call.tool_name)
        sys.stdout.write(f"{call.timestamp} {label}\n")
        if call.source_path:
            sys.stdout.write(f"  Source: {msgspec_dumps(call.source_path)}\n")
        suffix = " [truncated]" if call.arguments_truncated else ""
        sys.stdout.write(f"  Arguments: {call.arguments_preview}{suffix}\n")
    if not result.local_worker:
        sys.stdout.write("No process-local tool calls are retained for this run.\n")


def _show_activity(result) -> None:
    sys.stdout.write(
        f"Run {result.run_id}: {result.status}\n"
        f"Thread: {result.thread_id}\nLocal worker: {result.local_worker}\n"
    )
    if result.last_event_type is not None:
        age = (
            f"{result.seconds_since_event:.1f}s ago"
            if result.seconds_since_event is not None
            else "age unavailable"
        )
        sys.stdout.write(f"Last observed event: {result.last_event_type} ({age})\n")
    else:
        sys.stdout.write("No process-local activity is available.\n")
    if result.interrupt_requested:
        sys.stdout.write("Interruption requested; worker settlement is pending.\n")
    for event in result.recent_events:
        tool = f" tool={event.tool_name}" if event.tool_name else ""
        sys.stdout.write(f"- {event.timestamp} {event.event_type}{tool}\n")


async def _active_thread_run(client, thread_id: str) -> str | None:
    runs = tuple(
        run for run in await client.active_runs() if run.thread_id == thread_id
    )
    if len(runs) > 1:
        raise RuntimeError(
            "Multiple active runs for the thread; cannot select a target"
        )
    return runs[0].run_id if runs else None


async def _steer_thread(client, args) -> None:
    if getattr(args, "schedule", None) is not None:
        await _schedule_thread(client, args)
        return
    # The service decides queued-or-started atomically; no status pre-consult.
    result = await client.steer_thread(args.thread_id, args.message)
    if args.json:
        sys.stdout.write(msgspec_dumps(result) + "\n")
    elif result.status == "queued":
        sys.stdout.write(
            f"Message queued for thread {args.thread_id}, run {result.run_id} "
            f"(notification_id={result.notification_id}).\n"
        )
    else:
        sys.stdout.write(
            f"Thread {args.thread_id} was idle; started run {result.run_id} "
            f"(request_id={result.request_id}).\n"
        )


async def _schedule_thread(client, args) -> None:
    delivery = await client.schedule_thread(args.thread_id, args.message, args.schedule)
    if args.json:
        sys.stdout.write(msgspec_dumps(delivery) + "\n")
    else:
        sys.stdout.write(
            f"Scheduled delivery {delivery.delivery_id} for thread "
            f"{args.thread_id} at {delivery.available_at} "
            f"(status={delivery.status}).\n"
        )


async def _list_schedules(client, args) -> None:
    schedules = await client.list_schedules(args.thread_id)
    if args.json:
        sys.stdout.write(msgspec_dumps({"schedules": schedules}) + "\n")
        return
    from msgflux.runtime.service.local.listing import (  # noqa: PLC0415
        _write_listing,
    )

    rows = [msgspec.to_builtins(delivery) for delivery in schedules]
    _write_listing(
        "schedules",
        rows,
        (
            ("delivery_id", "DELIVERY_ID"),
            ("thread_id", "THREAD_ID"),
            ("status", "STATUS"),
            ("available_at", "AVAILABLE_AT"),
            ("source", "SOURCE"),
            ("content", "CONTENT"),
        ),
        as_json=False,
    )


async def _cancel_schedule(client, args) -> None:
    delivery_id = getattr(args, "delivery_id", None) or args.run_id
    delivery = await client.cancel_schedule(args.thread_id, delivery_id)
    if args.json:
        sys.stdout.write(msgspec_dumps(delivery) + "\n")
    else:
        sys.stdout.write(
            f"Cancelled schedule {delivery.delivery_id} for thread "
            f"{args.thread_id} (status={delivery.status}).\n"
        )


async def _interrupt_thread(client, args) -> None:
    run_id = await _active_thread_run(client, args.thread_id)
    requested = await client.interrupt(args.thread_id, run_id) if run_id else False
    if run_id is None and not any(
        thread.thread_id == args.thread_id for thread in await client.threads()
    ):
        raise KeyError(f"Unknown thread: {args.thread_id}")
    status = (
        "interrupt_requested"
        if requested
        else "not_active"
        if run_id is not None
        else "no_active_run"
    )
    result = {"thread_id": args.thread_id, "run_id": run_id, "status": status}
    if args.json:
        sys.stdout.write(msgspec_dumps(result) + "\n")
    elif requested:
        sys.stdout.write(f"Interruption requested for run {run_id}.\n")
    else:
        sys.stdout.write(f"No active run to interrupt for thread {args.thread_id}.\n")


def _service_actions(resource):
    return {
        "stop": _run_operation if resource == "threads" else _stop,
        "down": _stop,
        "delete": _run_operation,
        "inspect": _run_operation if resource == "runs" else _inspect_service,
        "resume": _run_operation,
        "interrupt": _run_operation,
        "watch": _run_operation,
        "steer": _run_operation,
        "result": _run_operation,
        "activity": _run_operation,
        "ls": _run_operation,
        "schedules-list": _run_operation,
        "schedules-cancel": _run_operation,
        "subscribe": _run_operation,
        "subscriptions": _run_operation,
        "unsubscribe": _run_operation,
    }


def _restart_command(args):
    if args.restart_timeout is not None and args.restart_timeout <= 0:
        raise SystemExit("--restart-timeout must be positive")
    from msgflux.runtime.service.local.discovery import (  # noqa: PLC0415
        restart_local_service,
    )

    async def restart() -> None:
        client = await restart_local_service(
            args.factory,
            config=args.config,
            runtime_dir=args.runtime_dir,
            cwd=args.cwd,
            restart_timeout=args.restart_timeout or 30,
        )
        try:
            health = await client.health()
            sys.stdout.write(
                f"Restarted AgentService {health.instance_id} at {client.base_url}\n"
            )
        finally:
            await client.aclose()

    asyncio.run(restart())


def _main(argv: Sequence[str] | None = None, *, resource: str = "service") -> None:
    raw = sys.argv[1:] if argv is None else argv
    if resource == "agents" and raw and raw[0] in {"add", "mcp"}:
        from msgflux.runtime.service.local.agent_config_cli import (  # noqa: PLC0415
            main as edit_agents,
        )

        return edit_agents(raw)
    args = _parser(resource).parse_args(_normalize_threads_schedules(raw, resource))
    _validate_options(args)
    if resource in {"agents", "deliveries"}:
        asyncio.run(_run_operation(args))
        return
    actions = _service_actions(resource)
    if args.action in actions:
        asyncio.run(actions[args.action](args))
        return
    if args.action == "status":
        _show_status(args)
        return
    if args.action == "init":
        _initialize_config(args)
        return
    if args.action == "restart":
        _restart_command(args)
        return
    if args.cwd is not None:
        os.chdir(args.cwd.expanduser().resolve())
    if args.factory is None and args.config is None:
        from msgflux.runtime.service.local.manifest import (  # noqa: PLC0415
            default_service_config_path,
            initialize_service_config,
        )

        args.config = initialize_service_config(default_service_config_path())

    from msgflux.runtime.service.local.runner import (  # noqa: PLC0415
        serve_local_service,
    )

    with asyncio.Runner(loop_factory=new_event_loop) as runner:
        runner.run(
            serve_local_service(
                args.factory,
                config=args.config,
                runtime_dir=args.runtime_dir,
                cwd=Path.cwd(),
            )
        )


def main(argv: Sequence[str] | None = None, *, resource: str = "service") -> None:
    """Run administration commands with concise operational errors."""
    try:
        _main(argv, resource=resource)
    except KeyboardInterrupt:
        sys.stderr.write("Interrupted.\n")
        raise SystemExit(130) from None
    except Exception as error:
        sys.stderr.write(f"Error: {exception_message(error)}\n")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
