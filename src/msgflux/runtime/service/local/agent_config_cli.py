"""Offline editing of agent declarations and MCP tool filters."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from msgflux.runtime.service.local.config_editing import (
    edit_service_config,
    toml_parser,
)
from msgflux.runtime.service.local.manifest import (
    default_service_config_path,
    load_service_manifest,
)
from msgflux.utils.msgspec import msgspec_dumps


def _parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, default=argparse.SUPPRESS)
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    parser = argparse.ArgumentParser(prog="msgflux agents", parents=[common])
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", parents=[common])
    add.add_argument("agent")
    add.add_argument("--preset", required=True)
    add.add_argument("--description")
    mcp = commands.add_parser("mcp", parents=[common])
    actions = mcp.add_subparsers(dest="action", required=True)
    for action in ("add", "tools", "remove"):
        command = actions.add_parser(action, parents=[common])
        command.add_argument("agent")
        command.add_argument("server")
        if action != "remove":
            filters = command.add_mutually_exclusive_group()
            filters.add_argument("--include", action="append", metavar="TOOL")
            filters.add_argument("--exclude", action="append", metavar="TOOL")
    actions.add_parser("list", parents=[common]).add_argument("agent")
    return parser


def _selection(entry):
    return {
        key: list(value)
        for key in ("include_tools", "exclude_tools")
        if (value := getattr(entry, key)) is not None
    }


def _read(args, path):
    manifest = load_service_manifest(path)
    if args.agent not in manifest.agents:
        raise ValueError(f"Agent {args.agent!r} is not declared")
    servers = manifest.agents[args.agent].mcp
    result = {"config_path": str(manifest.path), "agent": args.agent}
    if args.action == "list":
        return {**result, "servers": {k: _selection(v) for k, v in servers.items()}}
    if args.server not in servers:
        raise ValueError(
            f"MCP server {args.server!r} not configured for {args.agent!r}"
        )
    return {
        **result,
        "server": args.server,
        "filters": _selection(servers[args.server]),
        "changed": False,
    }


def _add_agent(agents, args):
    if args.agent in agents:
        raise ValueError(f"Agent {args.agent!r} already exists")
    table = toml_parser().table()
    table["preset"] = args.preset
    if args.description is not None:
        table["description"] = args.description
    agents[args.agent] = table


def _edit_servers(agents, args, result):
    if args.agent not in agents:
        raise ValueError(f"Agent {args.agent!r} is not declared")
    table = agents[args.agent]
    if "mcp" not in table:
        table["mcp"] = toml_parser().table()
    servers = table["mcp"]
    server = args.server
    result["server"] = server
    if args.action == "add":
        if server in servers:
            raise ValueError(f"MCP server {server!r} already configured")
        servers[server] = toml_parser().table()
    elif server not in servers:
        raise ValueError(f"MCP server {server!r} not configured for {args.agent!r}")
    if args.action == "remove":
        del servers[server]
        return
    if args.include or args.exclude:
        key, other = ("include_tools", "exclude_tools")
        if args.exclude:
            key, other = other, key
        values = args.include or args.exclude
        if any(not value.strip() for value in values):
            raise ValueError("Tool names must be non-empty")
        servers[server].pop(other, None)
        servers[server][key] = values
        result["filters"] = {key: values}


def _command(args):
    path = args.config or default_service_config_path()
    if args.command == "mcp" and (
        args.action == "list"
        or (args.action == "tools" and not (args.include or args.exclude))
    ):
        return _read(args, path)
    result = {"agent": args.agent}

    def mutate(document):
        if args.command == "add":
            _add_agent(document["agents"], args)
        else:
            _edit_servers(document["agents"], args, result)

    target, changed = edit_service_config(path, mutate, validate=load_service_manifest)
    return {**result, "config_path": str(target), "changed": changed}


def _print(args, result):
    if args.json:
        output = msgspec_dumps(result)
    elif args.command == "add":
        output = f"Added agent {result['agent']!r} in {result['config_path']}"
    elif args.action == "list":
        output = (
            "\n".join(
                f"{name}\t{msgspec_dumps(value)}"
                for name, value in result["servers"].items()
            )
            or f"No MCP servers configured for {result['agent']!r}."
        )
    elif args.action == "tools":
        output = f"{result['server']}\t{msgspec_dumps(result['filters'])}"
    else:
        verb = "Added" if args.action == "add" else "Removed"
        output = (
            f"{verb} MCP server {result['server']!r} for {result['agent']!r} "
            f"in {result['config_path']}"
        )
    sys.stdout.write(output + "\n")
    if not args.json and result.get("changed"):
        sys.stdout.write("Restart the service to apply the updated configuration.\n")


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    args.config = getattr(args, "config", None)
    args.json = getattr(args, "json", False)
    try:
        result = _command(args)
    except (OSError, ValueError, TypeError, RuntimeError, ImportError) as error:
        if args.json:
            sys.stdout.write(msgspec_dumps({"error": str(error)}) + "\n")
        else:
            sys.stderr.write(f"Error: {error}\n")
        raise SystemExit(1) from error
    _print(args, result)
