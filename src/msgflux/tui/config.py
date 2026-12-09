"""User configuration for mfx."""

import tomllib
from pathlib import Path
from re import fullmatch
from tempfile import NamedTemporaryFile
from typing import Literal

import msgspec
import tomlkit

from msgflux.nn.extensions.discovery import ExtensionConfig
from msgflux.runtime.service.local.files import process_lock

SubagentDisplay = Literal["hidden", "collapsed", "expanded"]


class MfxConfig(msgspec.Struct, forbid_unknown_fields=True):
    accent: str = "#ffc300"
    subagents: SubagentDisplay = "collapsed"
    auto_open_live: bool = True
    extensions: dict[str, ExtensionConfig] = msgspec.field(default_factory=dict)


def config_path(path: Path | None) -> Path:
    return path.expanduser() if path else Path.home() / ".msgflux" / "mfx.toml"


def load_config(path: Path | None) -> MfxConfig:
    source = config_path(path)
    try:
        with source.open("rb") as file:
            config = _convert_config(tomllib.load(file))
    except FileNotFoundError:
        if path is not None:
            raise
        return MfxConfig()
    if not fullmatch(r"#[0-9a-fA-F]{6}", config.accent):
        raise ValueError(f"{source}: accent must be a color in #RRGGBB format")
    return config


def save_subagent_display(path: Path | None, mode: SubagentDisplay) -> None:
    _save_preference(path, "subagents", value=mode)


def save_auto_open_live(path: Path | None, *, enabled: bool) -> None:
    _save_preference(path, "auto_open_live", value=enabled)


def _convert_config(values: dict) -> MfxConfig:
    if "auto_open_diff" in values:
        values.setdefault("auto_open_live", values.pop("auto_open_diff"))
    return msgspec.convert(values, type=MfxConfig, strict=True)


def _save_preference(path: Path | None, key: str, *, value: str | bool) -> None:
    """Atomically update one preference while preserving the rest of the TOML."""
    target = config_path(path).resolve()
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with process_lock(target.with_name(f".{target.name}.lock"), blocking=True):
        try:
            document = tomlkit.parse(target.read_text(encoding="utf-8"))
        except FileNotFoundError:
            document = tomlkit.document()
        document[key] = value
        _convert_config(document.unwrap())
        with NamedTemporaryFile(
            "w", encoding="utf-8", dir=target.parent, delete=False
        ) as file:
            candidate = Path(file.name)
            try:
                file.write(tomlkit.dumps(document))
                file.close()
                candidate.replace(target)
            finally:
                candidate.unlink(missing_ok=True)
