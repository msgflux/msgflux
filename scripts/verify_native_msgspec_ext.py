"""Verify the installed msgspec-ext native guard on Linux."""

import argparse
import sys
from importlib.metadata import version
from pathlib import Path

import msgspec_ext.json_guard as guard
from msgspec_ext import sqlite_guard
from packaging.version import Version

REQUIRED_SYMBOLS = (
    "ascii_buffer",
    "capture_indexed_maps",
    "chatml_json_parts",
    "copy_flat",
    "copy_plain_tree",
    "distinct_strings",
    "eligible",
    "eligible_text_indices",
    "escape_ascii",
    "is_plain_tree",
    "json_ascii_blocks",
    "json_size_cache",
    "json_size_step",
    "json_string_size",
    "json_text_parts",
    "json_tree_size",
    "json_utf8_blocks",
    "msgpack_map",
    "omit_string",
    "pending_records",
    "project_chatml",
    "project_map_prefix",
    "same_plain_tree",
    "string_identity_mask",
    "unique_strings",
    "validate_indexed_maps",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minimum-version", default="0.20.0")
    parser.add_argument("--expected-version")
    args = parser.parse_args()

    installed_version = version("msgspec-ext")
    if args.expected_version is not None:
        if installed_version != args.expected_version:
            raise SystemExit(
                f"expected msgspec-ext {args.expected_version}, "
                f"installed {installed_version}"
            )
    elif Version(installed_version) < Version(args.minimum_version):
        raise SystemExit(
            f"msgspec-ext {installed_version} is older than "
            f"minimum {args.minimum_version}"
        )

    missing = [
        name for name in REQUIRED_SYMBOLS if not callable(getattr(guard, name, None))
    ]
    if missing:
        raise SystemExit(f"missing native symbols: {', '.join(missing)}")

    path = Path(guard.__file__).resolve()
    if path.name.endswith(".py") or not path.is_relative_to(Path(sys.prefix).resolve()):
        raise SystemExit(f"native guard was not loaded from wheel: {path}")
    if not sqlite_guard._LIBRARY.is_file():
        raise SystemExit(f"missing SQLite guard library: {sqlite_guard._LIBRARY}")

    sys.stdout.write(
        f"msgspec-ext {installed_version} native guard loaded from {path}\n"
    )


if __name__ == "__main__":
    main()
