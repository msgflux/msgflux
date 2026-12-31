"""Edit local event source declarations and preview a stream without an agent."""

from __future__ import annotations

import argparse
import asyncio
import sys
from contextlib import aclosing
from pathlib import Path

import msgspec

from msgflux._private.event_loop import new_event_loop
from msgflux.accounts import Accounts
from msgflux.runtime.service.event_sources import EventSourceError
from msgflux.runtime.service.local.config_editing import edit_service_config
from msgflux.runtime.service.local.manifest import (
    default_service_config_path,
    load_event_sources,
    load_service_manifest,
)
from msgflux.utils.msgspec import msgspec_dumps


def _parser():
    parser = argparse.ArgumentParser(
        prog="msgflux events",
        description="Configure and preview local event sources without starting a run.",
    )
    commands = parser.add_subparsers(dest="action", required=True)
    status = commands.add_parser("status", help="show live service listener counts")
    status.add_argument("--runtime-dir", type=Path)
    status.add_argument("--json", action="store_true")
    status.set_defaults(resource="events")
    add = commands.add_parser("add", help="add an SSE alias to the service manifest")
    listing = commands.add_parser("list", help="list local source aliases")
    inspect = commands.add_parser("inspect", help="inspect one alias without secrets")
    listen = commands.add_parser("listen", help="read a feed without a subscription")
    for command in (add, listing, inspect, listen):
        if command is not listing:
            command.add_argument("name")
        command.add_argument(
            "--config", type=Path, default=default_service_config_path()
        )
        command.add_argument("--json", action="store_true")
    add.add_argument("--type", choices=("sse",), default="sse")
    add.add_argument("--url", required=True, help="trusted HTTP(S) SSE endpoint")
    add.add_argument("--auth", help="named account with a dedicated endpoint token")
    add.add_argument("--header-env", action="append", default=[], metavar="HEADER=ENV")
    add.add_argument("--read-timeout", type=float, help="maximum idle seconds")
    add.add_argument("--max-event-size", type=int, help="maximum event bytes")
    listen.add_argument("--event", default="message", help="SSE event name")
    listen.add_argument("--cursor", help="resume with Last-Event-ID")
    listen.add_argument("--limit", type=int, help="stop after this many events")
    return parser


def _add(args):
    config = {"type": args.type, "url": args.url}
    if args.auth is not None:
        config["auth"] = args.auth
    if args.read_timeout is not None:
        config["read_timeout"] = args.read_timeout
    if args.max_event_size is not None:
        config["max_event_size"] = args.max_event_size
    headers = {}
    for pair in args.header_env:
        name, _, env = pair.partition("=")
        if not env or name in headers:
            raise ValueError("Use --header-env HEADER=ENV once per header")
        headers[name] = env
    if headers:
        config["headers_env"] = headers

    def mutate(document):
        if "event_sources" not in document:
            document["event_sources"] = {}
        sources = document["event_sources"]
        if args.name in sources:
            raise ValueError("Event source already exists")
        sources[args.name] = config

    edit_service_config(args.config, mutate)
    return {"name": args.name, "status": "added", "restart_required": True}


def _summary(name, source):
    # Paths and query parameters can contain credentials too.
    return {
        "name": name,
        "type": source.type,
        "headers": sorted(source.headers_env),
        "read_timeout": source.read_timeout,
        "max_event_size": source.max_event_size,
    }


async def _listen(args, source):
    remaining = args.limit
    async with aclosing(source.listen(args.event, args.cursor)) as pages:
        async for page in pages:
            for event in page.events:
                if args.json:
                    record = {
                        "source": args.name,
                        "event": args.event,
                        **msgspec.structs.asdict(event),
                    }
                    text = msgspec_dumps(record)
                else:
                    text = (
                        f"{msgspec_dumps(event.event_id)}\t{msgspec_dumps(event.data)}"
                    )
                sys.stdout.write(text + "\n")
                sys.stdout.flush()
                if remaining is not None:
                    remaining -= 1
                    if not remaining:
                        return


def _execute(args):
    if args.action == "status":
        from msgflux.runtime.service.local.cli import _run_operation  # noqa: PLC0415

        return asyncio.run(_run_operation(args))
    if args.action == "add":
        return _add(args)
    sources = load_event_sources(args.config)
    if args.action == "list":
        return {"sources": [_summary(k, v) for k, v in sorted(sources.items())]}
    if args.name not in sources:
        raise ValueError("Unknown event source")
    source = sources[args.name]
    if args.action == "inspect":
        return _summary(args.name, source)
    accounts = None
    if source.auth:
        accounts = Accounts(load_service_manifest(args.config).defaults.accounts_dir)
    with asyncio.Runner(loop_factory=new_event_loop) as runner:
        return runner.run(_listen(args, source.create(accounts)))


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.action == "listen":
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
        if not args.event.strip():
            parser.error("--event cannot be empty")
    try:
        result = _execute(args)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (EventSourceError, OSError, ValueError, RuntimeError, ImportError) as exc:
        if args.json:
            sys.stdout.write(msgspec_dumps({"error": str(exc)}) + "\n")
        else:
            sys.stderr.write(f"Error: {exc}\n")
        raise SystemExit(1) from None
    _print_result(args, result)


def _print_result(args, result):
    if result is None:
        return
    if args.json:
        sys.stdout.write(msgspec_dumps(result) + "\n")
    elif args.action == "list":
        sys.stdout.write("NAME\tTYPE\n")
        for item in result["sources"]:
            sys.stdout.write(f"{item['name']}\t{item['type']}\n")
    elif args.action == "add":
        sys.stdout.write(
            f"Added {args.name}. Restart the service to apply the change.\n"
        )
    else:
        for key, value in result.items():
            sys.stdout.write(f"{key}: {value}\n")
