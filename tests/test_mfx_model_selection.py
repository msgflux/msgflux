"""Interactive catalog filtering and manual model selection."""

from unittest.mock import AsyncMock

import pytest

from msgflux.runtime.service.records import (
    AccountModelCatalog,
    CatalogModel,
    CatalogProvider,
    ModelAccounts,
    ServiceThread,
)
from msgflux.tui.backend import TerminalSession


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["catalog", "manual", "manual_path"])
async def test_model_picker_selects_account_filters_and_creates_thread(entry):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App

    model = "opencode-go/glm-5.3" if entry == "catalog" else "opencode-go/team/unlisted"
    client = AsyncMock()
    client.model_accounts.return_value = ModelAccounts("default", ("default", "work"))
    client.account_model_catalog.return_value = AccountModelCatalog(
        "work",
        (CatalogProvider("opencode-go", (CatalogModel("glm-5.3", "GLM"),)),),
    )
    original = ServiceThread("old", "coding", "/project", account_name="work")
    created = ServiceThread(
        "new", "coding", "/project", model=model, account_name="work"
    )
    client.open_thread.return_value = created
    app = App(TerminalSession(client, original), AsyncMock())
    app.draft.text = "/model"
    app.send_draft()
    await app.submission
    assert app.picker.selected == ("work", "work")

    async def choose():
        app.key("enter", "")
        await app.submission

    await choose()
    client.account_model_catalog.assert_awaited_once_with("work")
    if entry == "manual":
        app.key("paste", "unlisted")
        await choose()
        assert app.picker.selected == ("opencode-go", "opencode-go")
        await choose()
        app.key("paste", "team/unlisted")
    elif entry == "manual_path":
        app.key("paste", model)
    else:
        app.key("paste", "glm")
        assert app.picker.selected[1] == model

    await choose()
    client.open_thread.assert_awaited_once_with(
        agent_id="coding",
        cwd="/project",
        model=model,
        account_name="work",
        require_configured_model=True,
    )
    assert app.session.thread == created
    assert app.session.account_name == "work"


@pytest.mark.asyncio
async def test_startup_model_passes_account_and_requires_configured_provider(
    tmp_path, monkeypatch
):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from argparse import Namespace
    from unittest.mock import Mock

    from msgflux.tui import app as terminal_app

    client = AsyncMock()
    client.open_thread.return_value = ServiceThread(
        "new", "coding", str(tmp_path), model="opencode-go/glm-5.3", account_name="work"
    )
    monkeypatch.setattr(
        terminal_app, "connect_local_service", AsyncMock(return_value=client)
    )
    monkeypatch.setattr(terminal_app, "create_input", Mock())
    monkeypatch.setattr(terminal_app.App, "run", AsyncMock())
    result = await terminal_app.run(
        Namespace(
            agent="coding",
            model="opencode-go/glm-5.3",
            account_name="work",
            cwd=tmp_path,
            thread=None,
            config=None,
            mfx_config=None,
            runtime_dir=None,
        )
    )
    assert result == ("new", False, "work")
    client.open_thread.assert_awaited_once_with(
        "coding",
        thread_id=None,
        cwd=tmp_path,
        model="opencode-go/glm-5.3",
        account_name="work",
        require_configured_model=True,
    )


@pytest.mark.asyncio
async def test_model_picker_offers_login_for_an_account_without_configured_providers():
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App

    client = AsyncMock()
    client.model_accounts.return_value = ModelAccounts("default", ("default",))
    client.account_model_catalog.return_value = AccountModelCatalog("default", ())
    app = App(TerminalSession(client, ServiceThread("old", "coding")), AsyncMock())
    app.draft.text = "/model"
    app.send_draft()
    await app.submission
    app.key("enter", "")
    await app.submission
    assert app.picker is None
    assert "/login" in app.transcript.messages[-1].text
    assert app.transcript.messages[-1].role == "/model"
    client.open_thread.assert_not_awaited()


def test_model_groups_render_without_changing_filtering_or_hit_targets():
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from io import StringIO

    from termflow.live import DEFAULT
    from termflow.live.buffer import BOLD

    from msgflux.tui.app import App
    from msgflux.tui.dialogs.model_picker import ModelPicker
    from msgflux.tui.rendering.surface import Surface

    catalog = AccountModelCatalog(
        "work",
        (
            CatalogProvider(
                "opencode-go",
                (
                    CatalogModel("glm-5.3", "GLM Expert"),
                    CatalogModel("deepseek", "DeepSeek"),
                ),
            ),
            CatalogProvider("openrouter", (CatalogModel("team/model", "Model"),)),
        ),
    )
    surface = Surface(StringIO(), "#ffc300")
    thread = ServiceThread("old", "coding")
    app = App(TerminalSession(AsyncMock(), thread), surface)
    app.picker = picker = ModelPicker(catalog, AsyncMock())

    def render(height=14):
        surface.paint(
            app.transcript, app.draft, thread, "Ready", (60, height), picker=picker
        )
        return [surface.previous.row_text(y).strip() for y in range(height)]

    rows = render()
    assert rows.count("opencode-go") == rows.count("openrouter") == 1
    highlighted = rows.index("\u203a glm-5.3 (GLM Expert)")
    frame = surface.previous
    marker = frame.row_text(highlighted).index("\u203a")
    label = frame.row_text(highlighted).index("glm-5.3")
    assert frame.fg[highlighted * 60 + marker] == 0xFFC300
    assert frame.attrs[highlighted * 60 + label] & BOLD
    assert frame.bg[highlighted * 60 + label] == DEFAULT
    assert "deepseek" in rows
    assert "team/model (Model)" in rows
    assert rows.index("opencode-go") not in surface.picker_rows
    assert rows.index("openrouter") not in surface.picker_rows

    app.click(0, rows.index("team/model (Model)"))
    assert picker.selected[1] == "openrouter/team/model"
    compact = render(height=5)
    assert "openrouter" in compact
    assert "\u203a team/model (Model)" in compact

    for query in ("opencode-go/glm-5.3", "expert", "opencode-go"):
        picker.filter(query)
        assert picker.selected[1] == "opencode-go/glm-5.3"
        assert "openrouter" not in render()


@pytest.mark.asyncio
async def test_model_account_picker_shows_providers_before_loading_models():
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from io import StringIO

    from msgflux.tui.app import App
    from msgflux.tui.rendering.surface import Surface

    client = AsyncMock()
    client.model_accounts.return_value = ModelAccounts(
        "default",
        ("default", "work", "empty"),
        {
            "default": ("openai",),
            "work": ("openai-codex", "opencode-go", "openrouter", "vllm"),
            "empty": (),
        },
    )
    surface = Surface(StringIO(), "#ffc300")
    thread = ServiceThread("old", "coding", account_name="work")
    app = App(TerminalSession(client, thread), surface)
    app.draft.text = "/model"
    app.send_draft()
    await app.submission
    assert app.picker.selected[1] == "work"
    surface.paint(
        app.transcript, app.draft, thread, "Ready", (35, 15), picker=app.picker
    )
    frame_rows = [surface.previous.row_text(y) for y in range(15)]
    rows = [row.strip() for row in frame_rows]
    accounts = [
        next(
            y
            for y, row in enumerate(rows)
            if row.removeprefix("\u203a ").startswith(account + " ")
        )
        for account in ("default", "work", "empty")
    ]
    default, work, empty = accounts
    assert rows[work].startswith("\u203a work")
    assert rows[default + 1] == "openai"
    assert frame_rows[default].index("default") == frame_rows[default + 1].index(
        "openai"
    )
    counts = ("1 provider", "4 providers", "0 providers")
    assert {
        frame_rows[y].index(count) + len(count) for y, count in zip(accounts, counts)
    } == {34}
    work_providers = rows[work + 1 : empty]
    assert len(work_providers) > 1
    assert all(
        provider in " ".join(work_providers)
        for provider in ("openai-codex", "opencode-go", "openrouter", "vllm")
    )
    assert rows[empty + 1] == "No chat providers configured"
    app.click(0, rows.index("openai"))
    assert app.picker.selected[1] == "default"
    client.account_model_catalog.assert_not_awaited()


@pytest.mark.asyncio
async def test_effort_picker_draws_fixed_scale_and_distinguishes_selection():
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from io import StringIO

    from msgflux.runtime.service.records import ThreadReasoningEffort
    from msgflux.tui.app import App
    from msgflux.tui.rendering.surface import Surface

    client = AsyncMock()
    client.thread_reasoning_effort.return_value = ThreadReasoningEffort(
        "medium", "high", ("none", "medium", "high", "xhigh", "ultra")
    )
    client.set_thread_reasoning_effort.return_value = ThreadReasoningEffort(
        "medium", "ultra", ("none", "medium", "high", "xhigh", "ultra")
    )
    surface = Surface(StringIO(), "#ffc300")
    thread = ServiceThread("old", "coding")
    app = App(TerminalSession(client, thread), surface)

    app.draft.text = "/effort"
    app.send_draft()
    await app.submission
    assert [option for option, _ in app.picker.matches] == [
        "medium",
        "high",
        "xhigh",
        "ultra",
    ]
    app.key("down", "")
    assert app.picker.selected[1] == "xhigh"

    def render():
        surface.paint(
            app.transcript, app.draft, thread, "Ready", (60, 16), picker=app.picker
        )
        return [surface.previous.row_text(y) for y in range(16)]

    rows = render()
    expectations = {"medium": 3, "high": 4, "xhigh": 5, "ultra": 7}
    for level, filled in expectations.items():
        y, row = next((y, row) for y, row in enumerate(rows) if level in row.split())
        assert "▰" * filled + "▱" * (7 - filled) in row
        assert surface.previous.fg[y * 60 + row.index("▰")] == 0xFFC300
        if filled < 7:
            assert surface.previous.fg[y * 60 + row.index("▱")] == 0x909090
    assert any("● current" in row and "medium" in row for row in rows)
    assert any("○ pending" in row and "high" in row.split() for row in rows)
    assert any("\u203a xhigh" in row for row in rows)

    app.key("paste", "ultra")
    assert any("▰" * 7 in row for row in render())
    app.key("enter", "")
    await app.submission
    client.set_thread_reasoning_effort.assert_awaited_once_with("old", "ultra")

    app.draft.text = "/effort none"
    app.send_draft()
    await app.submission
    client.set_thread_reasoning_effort.assert_awaited_once()
