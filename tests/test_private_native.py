"""Tests for the central msgspec-ext native guard detection."""

import types

import pytest

from msgflux._private import native


def test_requires_native_guard_matches_supported_wheel_targets(monkeypatch):
    def target(
        implementation="cpython", system="linux", machine="x86_64", libc="glibc"
    ):
        monkeypatch.setattr(
            native,
            "sys",
            types.SimpleNamespace(
                implementation=types.SimpleNamespace(name=implementation),
                platform=system,
                version_info=(3, 12),
            ),
        )
        monkeypatch.setattr(
            native,
            "platform",
            types.SimpleNamespace(
                machine=lambda: machine,
                libc_ver=lambda: (libc, "2.39"),
            ),
        )
        return native._requires_native_guard()

    assert target()
    assert not target(implementation="pypy")
    assert not target(system="darwin", machine="arm64", libc="")
    assert not target(system="win32", machine="AMD64", libc="")
    assert not target(machine="aarch64")
    assert not target(libc="musl")
    monkeypatch.setattr(
        native,
        "sys",
        types.SimpleNamespace(
            implementation=types.SimpleNamespace(name="cpython"),
            platform="linux",
            version_info=(3, 15),
        ),
    )
    assert not native._requires_native_guard()


def test_missing_symbol_fails_on_supported_native_target(monkeypatch):
    monkeypatch.setattr(native, "_requires_native_guard", lambda: True)
    monkeypatch.setattr(native, "_json_guard", types.SimpleNamespace())
    with pytest.raises(RuntimeError, match="missing required symbol 'eligible'"):
        native._symbol("eligible")


@pytest.mark.parametrize("guard", [None, types.SimpleNamespace()])
def test_missing_symbol_is_optional_on_fallback_targets(monkeypatch, guard):
    monkeypatch.setattr(native, "_requires_native_guard", lambda: False)
    monkeypatch.setattr(native, "_json_guard", guard)
    assert native._symbol("eligible") is None
