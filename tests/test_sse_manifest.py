"""Resolve host-configured SSE aliases before restoring agent subscriptions."""

import pytest

from msgflux.runtime.service.local import cli
from msgflux.runtime.service.local.config_editing import edit_service_config
from msgflux.runtime.service.local.manifest import (
    load_event_sources,
    load_service_manifest,
)
from msgflux.runtime.service.local.runner import build_manifest_service

_CONFIG = """
[defaults]
agent = "worker"
[agents.worker]
factory = "tests.test_local_service_runner:local_factory"
[[agents.worker.subscriptions]]
source = "alerts"
event = "notice"
[event_sources.alerts]
type = "sse"
url = "http://127.0.0.1:9/feed"
headers_env = { Authorization = "UNSET_KEY" }
"""


@pytest.mark.asyncio
async def test_config_alias_is_resolved_before_reconciliation(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(_CONFIG)
    manifest = load_service_manifest(path)
    assert manifest.event_sources == load_event_sources(path)
    (sub,) = manifest.agents["worker"].subscriptions
    assert sub.server == sub.source == "alerts"
    service = build_manifest_service(path, tmp_path / "runtime", tmp_path)
    try:
        assert not service._subscriptions.tasks
        service.start_subscriptions()
        (row,) = await service.list_agent_subscriptions("worker")
        assert row.server == row.source == "alerts"
    finally:
        await service.aclose()
        service.store.close()
    edit_service_config(path, lambda doc: None)
    assert "server =" not in path.read_text()


@pytest.mark.parametrize(
    "old,new",
    [
        ('source = "alerts"', 'source = "mcp"'),
        ("event_sources.alerts", "event_sources.mcp"),
        ('type = "sse"', 'type = "unknown"'),
        ("http://127.0.0.1:9", "http://user:secret@host"),
        ("headers_env", "headers"),
    ],
)
def test_reject_invalid_sources(tmp_path, old, new):
    path = tmp_path / "config.toml"
    path.write_text(_CONFIG.replace(old, new))
    with pytest.raises(ValueError):
        load_service_manifest(path)


@pytest.mark.parametrize("resource", ["threads", "agents"])
def test_subscribe_alias_uses_source_label(resource):
    parser = cli._parser(resource)
    args = parser.parse_args(
        ["subscribe", "worker", "--source", "alerts", "--event", "notice"]
    )
    cli._validate_options(args)
    assert cli._subscription_options(args)["server"] == "alerts"
    args = parser.parse_args(["subscribe", "worker", "--event", "notice"])
    with pytest.raises(SystemExit, match="--server"):
        cli._validate_options(args)
