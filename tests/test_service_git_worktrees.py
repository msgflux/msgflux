"""Managed native Git worktree creation on the Agent Service host."""

import asyncio
import subprocess
from pathlib import Path
from shutil import which
from types import SimpleNamespace

import httpx2
import pytest

from msgflux.runtime.service import ServiceBusyError, ServiceConflictError
from msgflux.runtime.service.git_worktrees import GitWorktreeConfig, GitWorktrees


def git(repo, *arguments):
    executable = which("git")
    if executable is None:
        pytest.skip("Git is unavailable")
    return subprocess.check_output([executable, "-C", str(repo), *arguments])  # noqa: S603


@pytest.fixture
def repo(tmp_path):
    checkout = tmp_path / "checkout directory"
    hooks = tmp_path / "hooks"
    checkout.mkdir()
    hooks.mkdir()
    git(checkout, "init", "-q", "--template=")
    git(checkout, "config", "core.hooksPath", str(hooks))
    (checkout / "tracked.txt").write_text("hello")
    git(checkout, "add", "tracked.txt")
    git(
        checkout,
        "-c",
        "user.name=MFX Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-qm",
        "initial",
    )
    return checkout


@pytest.mark.asyncio
async def test_worktree_http_lists_creates_and_opens_a_native_checkout(repo, tmp_path):
    pytest.importorskip("litestar")
    from msgflux.runtime.service.http import (
        AgentServiceClient,
        AgentServiceHTTPError,
        create_service_app,
    )
    from msgflux.runtime.service.local.runner import _make_manifest_service

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    manifest = tmp_path / "config.toml"
    manifest.write_text(
        '[defaults]\nagent = "main"\n'
        '[agents.main]\nfactory = "tests.test_local_service_runner:local_factory"\n'
        '[worktrees]\ndirectory = "managed"\nmax_per_repo = 1\nmin_free_bytes = 0\n'
    )
    service, _, _ = _make_manifest_service(manifest, runtime, repo)
    app = create_service_app(service, token="test-token")
    transport = httpx2.ASGITransport(app=app)
    try:
        async with httpx2.AsyncClient(transport=transport) as raw:
            client = AgentServiceClient(
                "http://service.test", token="test-token", client=raw
            )
            source = await client.open_thread("main", cwd=repo)
            with pytest.raises(AgentServiceHTTPError, match="single path component"):
                await client.create_worktree(
                    source.thread_id, "escape", directory="../escape"
                )
            with pytest.raises(AgentServiceHTTPError, match="contain whitespace"):
                await client.create_worktree(
                    source.thread_id, "feat/whitespace", directory="build space"
                )
            (original,) = await client.list_worktrees(source.thread_id)
            assert original.path == str(repo) and not original.managed
            created = await client.create_worktree(
                source.thread_id,
                "feat/new-worktree",
                base=original.commit,
                directory="build-space",
            )
            assert created.branch == "feat/new-worktree" and created.managed
            destination = Path(created.path)
            assert destination.name == "build-space"
            assert destination.is_relative_to(tmp_path / "managed")
            assert (destination / "tracked.txt").read_text() == "hello"
            new_thread = await client.open_thread("main", cwd=created.path)
            assert new_thread.cwd == created.path
            assert await client.list_worktrees(new_thread.thread_id) == (
                original,
                created,
            )
    finally:
        await service.aclose()
        service.store.close()


@pytest.mark.asyncio
async def test_worktree_limit_is_shared_by_concurrent_creators(repo, tmp_path):
    config = GitWorktreeConfig(max_per_repo=1, min_free_bytes=0)
    managers = [GitWorktrees(tmp_path / "managed", config) for _ in range(2)]
    outcomes = await asyncio.gather(
        asyncio.to_thread(managers[0].create, repo, "first"),
        asyncio.to_thread(managers[1].create, repo, "second"),
        return_exceptions=True,
    )
    (conflict,) = [
        result
        for result in outcomes
        if isinstance(result, (ServiceConflictError, ServiceBusyError))
    ]
    assert "limit reached" in str(conflict) or "being created" in str(conflict)
    assert sum(entry.managed for entry in managers[0].list(repo)) == 1


def test_worktree_checks_checkout_size_in_addition_to_disk_reserve(
    repo, tmp_path, monkeypatch
):
    from msgflux.runtime.service import git_worktrees

    monkeypatch.setattr(
        git_worktrees, "disk_usage", lambda _: SimpleNamespace(free=104)
    )
    manager = GitWorktrees(tmp_path / "managed", GitWorktreeConfig(min_free_bytes=100))
    with pytest.raises(ServiceConflictError, match="Insufficient disk space"):
        manager.create(repo, "too-large")
    assert len(manager.list(repo)) == 1
    assert not git(repo, "branch", "--list", "too-large")


def test_worktree_hook_failure_remains_registered_and_consumes_a_slot(repo, tmp_path):
    hook = tmp_path / "hooks" / "post-checkout"
    hook.write_text("#!/bin/sh\nprintf 'hook ran' > hook-output\nexit 7\n")
    hook.chmod(0o755)
    manager = GitWorktrees(
        tmp_path / "managed", GitWorktreeConfig(max_per_repo=1, min_free_bytes=0)
    )
    with pytest.raises(
        ServiceConflictError, match=r"registered.*checkout setup failed"
    ):
        manager.create(repo, "hook-failed")
    _, created = manager.list(repo)
    assert created.managed and created.branch == "hook-failed"
    assert (Path(created.path) / "hook-output").read_text() == "hook ran"
    with pytest.raises(ServiceConflictError, match="limit reached"):
        manager.create(repo, "no-free-slot")
