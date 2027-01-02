"""Tests for the central msgspec-ext native guard detection."""

import types

import pytest

from msgflux._private import native


def test_missing_symbol_fails_when_native_guard_is_present(monkeypatch):
    monkeypatch.setattr(native, "_json_guard", types.SimpleNamespace())
    with pytest.raises(RuntimeError, match="missing required symbol 'eligible'"):
        native._symbol("eligible")


def test_missing_native_guard_uses_runtime_fallback(monkeypatch):
    monkeypatch.setattr(native, "_json_guard", None)
    assert native._symbol("eligible") is None
    assert native._symbol("json_utf8_blocks") is None
