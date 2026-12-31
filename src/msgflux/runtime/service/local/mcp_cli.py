"""Local administration commands for configured MCP servers."""

from __future__ import annotations

import argparse
import asyncio
import math
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Sequence

from msgflux.utils.msgspec import msgspec_dumps


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="msgflux mcp",
        description=(
            "Inspect and administer MCP servers registered on the running local "
            "AgentService."
        ),
    )
    commands = parser.add_subparsers(dest="action", required=True)
    add = commands.add_parser("add", help="add a trusted local MCP server config")
    add.add_argument("name")
    add.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    add.add_argument("--command", help="stdio server executable")
    add.add_argument("--arg", action="append", default=None, help="stdio argument")
    add.add_argument(
        "--args", nargs="+", default=None, help="space-separated stdio arguments"
    )
    add.add_argument("--base-url", help="HTTP MCP server URL")
    add.add_argument(
        "--scope", choices=("service", "workspace", "thread"), default="service"
    )
    add.add_argument("--startup", choices=("lazy", "eager", "disabled"), default="lazy")
    add.add_argument(
        "--schema-cache", action="store_true", help="persist discovered MCP schemas"
    )
    add.add_argument(
        "--schema-ttl",
        type=_positive_seconds,
        default=86400.0,
        help="schema cache lifetime in seconds (default: 86400)",
    )
    add.add_argument(
        "--idle-timeout",
        type=_positive_seconds,
        help="disconnect after this many seconds without an active lease",
    )
    listing = commands.add_parser("list", help="list registered MCP servers")
    status = commands.add_parser("status", help="show MCP server status")
    status.add_argument("name", nargs="?")
    subparsers = [add, listing, status]
    for action in ("connect", "disconnect", "remove"):
        command = commands.add_parser(action, help=f"{action} an MCP server")
        command.add_argument("name")
        subparsers.append(command)
    tools = commands.add_parser("tools", help="list tools exposed by an MCP server")
    tools.add_argument("name")
    tools.add_argument("--workspace-id", help="workspace scope identifier")
    tools.add_argument("--thread-id", help="thread scope identifier")
    subparsers.append(tools)
    for command in subparsers:
        # Subparsers share these options; argparse accepts them after an action.
        command.add_argument("--runtime-dir", type=Path, help="local runtime dir")
        command.add_argument("--json", action="store_true", help="JSON output")
    return parser


def _positive_seconds(value: str) -> float:
    try:
        ttl = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a number") from None
    if not math.isfinite(ttl) or ttl <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number of seconds")
    return ttl


def _validate_add(parser: argparse.ArgumentParser, args) -> dict:  # noqa: C901
    name = args.name.strip()
    if not name:
        parser.error("add requires a non-empty NAME")
    args_value = args.args
    if args.arg is not None and args_value is not None:
        parser.error("use either --arg or --args, not both")
    if args.arg is not None:
        args_value = args.arg
    config = {
        "name": name,
        "transport": args.transport,
        "scope": args.scope,
        "startup": args.startup,
    }
    if args.transport == "stdio":
        if not args.command or not args.command.strip():
            parser.error("stdio add requires --command")
        if args.base_url is not None:
            parser.error("stdio add does not accept --base-url")
        config["command"] = args.command
        if args_value is not None:
            config["args"] = args_value
    else:
        if not args.base_url or not args.base_url.strip():
            parser.error("http add requires --base-url")
        if args.command is not None or args_value is not None:
            parser.error("http add does not accept --command or --arg/--args")
        config["base_url"] = args.base_url
    if args.idle_timeout is not None:
        config["idle_timeout"] = args.idle_timeout
    if args.schema_cache:
        config["schema_cache"] = True
    if args.schema_ttl != 86400.0:
        config["schema_ttl"] = args.schema_ttl
    return config


@asynccontextmanager
async def _service_client(runtime_dir: Path | None):
    from msgflux.runtime.service.http.client import AgentServiceClient  # noqa: PLC0415
    from msgflux.runtime.service.local import inspect_local_service  # noqa: PLC0415
    from msgflux.runtime.service.local.files import read_record  # noqa: PLC0415

    status = await inspect_local_service(runtime_dir=runtime_dir)
    if status.status != "running":
        raise RuntimeError(
            f"AgentService is {status.status}; MCP commands require an active service"
        )
    record = read_record(Path(status.runtime_dir))
    if record is None or record.instance_id != status.instance_id:
        raise RuntimeError("Local daemon identity changed during inspection")
    client = AgentServiceClient(record.url, token=record.token)
    try:
        health = await client.health()
        if health.instance_id != record.instance_id:
            raise RuntimeError("Local daemon identity changed during inspection")
        yield client
    finally:
        await client.aclose()


async def _execute(args):
    async with _service_client(args.runtime_dir) as client:
        if args.action == "add":
            await client.add_mcp_server(args.config)
            return {"name": args.config["name"], "status": "added"}
        if args.action == "remove":
            await client.remove_mcp_server(args.name)
            return {"name": args.name, "status": "removed"}
        if args.action == "connect":
            await client.connect_mcp_server(args.name)
            return {"name": args.name, "status": "connected"}
        if args.action == "disconnect":
            await client.disconnect_mcp_server(args.name)
            return {"name": args.name, "status": "disconnected"}
        if args.action == "tools":
            tools = await client.mcp_server_tools(
                args.name,
                workspace_id=args.workspace_id,
                thread_id=args.thread_id,
            )
            return {"server": args.name, "tools": tools}
        if args.action == "status" and args.name is not None:
            return await client.mcp_server(args.name)
        servers = await client.mcp_servers()
        if args.action == "status":
            return {"servers": servers}
        return {"servers": servers}


def _print_servers(servers: list[dict]) -> None:
    if not servers:
        sys.stdout.write("No MCP servers.\n")
        return
    sys.stdout.write("NAME\tSCOPE\tSTARTUP\tTRANSPORT\tSTATUS\tTOOLS\n")
    for item in servers:
        sys.stdout.write(
            f"{item['name']}\t{item['scope']}\t{item['startup']}\t"
            f"{item['transport']}\t{item['status']}\t{item['tool_count']}\n"
        )


def _print_result(args, result: dict) -> None:  # noqa: C901
    if args.json:
        sys.stdout.write(msgspec_dumps(result) + "\n")
        return
    if args.action in {"add", "remove", "connect", "disconnect"}:
        verb = {
            "add": "Added",
            "remove": "Removed",
            "connect": "Connected",
            "disconnect": "Disconnected",
        }[args.action]
        sys.stdout.write(f"{verb} MCP server {result['name']!r}.\n")
        return
    if args.action == "tools":
        if not result["tools"]:
            sys.stdout.write(f"MCP server {result['server']!r} exposes no tools.\n")
            return
        for tool in result["tools"]:
            description = tool.get("description") or ""
            sys.stdout.write(f"{tool['name']}\t{description}\n")
        return
    if args.action == "status":
        if "servers" in result:
            _print_servers(result["servers"])
            return
        for key in ("name", "scope", "startup", "transport", "status", "tool_count"):
            sys.stdout.write(f"{key}: {result[key]}\n")
        for key in ("schema_cache", "schema_ttl", "idle_timeout"):
            if key in result:
                sys.stdout.write(f"{key}: {result[key]}\n")
        return
    _print_servers(result["servers"])


def main(argv: Sequence[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.action == "add":
        args.config = _validate_add(parser, args)
    try:
        result = asyncio.run(_execute(args))
    except KeyboardInterrupt:
        sys.stderr.write("Interrupted.\n")
        raise SystemExit(130) from None
    except Exception as error:
        if args.json:
            sys.stdout.write(msgspec_dumps({"error": str(error)}) + "\n")
        else:
            sys.stderr.write(f"Error: {error}\n")
        raise SystemExit(1) from None
    _print_result(args, result)
