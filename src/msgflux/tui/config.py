"""User configuration for mfx."""

import tomllib
from pathlib import Path
from re import fullmatch

import msgspec

from msgflux.nn.extensions.discovery import ExtensionConfig


class MfxConfig(msgspec.Struct, forbid_unknown_fields=True):
    accent: str = "#ffc300"
    extensions: dict[str, ExtensionConfig] = msgspec.field(default_factory=dict)


def load_config(path: Path | None) -> MfxConfig:
    source = path.expanduser() if path else Path.home() / ".msgflux" / "mfx.toml"
    try:
        with source.open("rb") as file:
            config = msgspec.convert(tomllib.load(file), type=MfxConfig)
    except FileNotFoundError:
        if path is not None:
            raise
        return MfxConfig()
    if not fullmatch(r"#[0-9a-fA-F]{6}", config.accent):
        raise ValueError(f"{source}: accent must be a color in #RRGGBB format")
    return config
