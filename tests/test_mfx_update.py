"""MFX delegates package replacement to the existing CLI updater."""

import asyncio
from io import StringIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from msgflux.tui.builtin import update
from msgflux.tui.commands import register_commands
from msgflux.tui.extensions import ExtensionAPI


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "active", "expected"),
    [
        ("1.0", [], "up to date"),
        ("1.1", [object()], "1 active run"),
        ("1.1", [], None),
    ],
)
async def test_update_command_only_detaches_for_an_available_update(
    monkeypatch, target, active, expected
):
    monkeypatch.setattr(update, "__version__", "1.0")
    monkeypatch.setattr(
        update, "selected_index", Mock(return_value="https://index.test/")
    )
    latest = Mock(return_value=target)
    validate_installation = Mock()
    monkeypatch.setattr(update, "latest_version", latest)
    monkeypatch.setattr(update, "tool_installation", validate_installation)
    client = SimpleNamespace(active_runs=AsyncMock(return_value=active))
    app = SimpleNamespace(
        session=SimpleNamespace(client=client),
        closed=asyncio.Event(),
        notice="",
        update_requested=False,
    )
    notices = []

    def notify(message):
        app.notice = message
        notices.append(message)

    app.notify = notify
    registry = ExtensionAPI()
    register_commands(registry, app)
    result = await registry.commands["update"].handler("", None)
    latest.assert_called_once_with(prereleases=False, index_url="https://index.test/")
    assert notices == ["Checking for updates…", ""]
    assert app.closed.is_set() == app.update_requested == (expected is None)
    if expected is None:
        assert result is None
    else:
        assert expected in result
    if target == "1.0":
        validate_installation.assert_not_called()
        client.active_runs.assert_not_awaited()
    else:
        validate_installation.assert_called_once_with()
        client.active_runs.assert_awaited_once_with()


def test_update_cli_handoff_preserves_the_runtime_and_resume_command(
    monkeypatch, tmp_path
):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux._private import updates
    from msgflux.tui import app, cli

    terminal = Mock(isatty=Mock(return_value=True))
    stderr = StringIO()
    monkeypatch.setattr(cli.sys, "stdin", terminal)
    monkeypatch.setattr(cli.sys, "stdout", terminal)
    monkeypatch.setattr(cli.sys, "stderr", stderr)
    completed = AsyncMock(return_value=("thread", True, "switched"))
    monkeypatch.setattr(app, "run", completed)
    runtime = str(tmp_path / "runtime")

    def install(arguments, *, command):
        completed.assert_awaited_once()
        assert arguments == ["--runtime-dir", runtime]
        assert command == "update"
        raise SystemExit(1)

    monkeypatch.setattr(updates, "main", install)
    with pytest.raises(SystemExit) as failure:
        cli.main(["--runtime-dir", runtime, "--account-name", "work"])
    assert failure.value.code == 1
    resume = stderr.getvalue()
    assert "mfx --resume thread" in resume
    assert runtime in resume
    assert "--account-name switched" in resume
