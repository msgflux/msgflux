"""Semantic colors for the side panel."""

import os
import subprocess
from shutil import which

DIRECTORY = "#D4B15A"
ACCENT = "#FFC107"
READ = "#8ABFE5"
SEARCH = "#B5A0DB"
SUCCESS = "#72C99A"
ERROR = "#F08080"
MUTED = "#999199"
DIFF_ADD = "#4DFFBC"
DIFF_REMOVE = "#FF4D4D"

_LIGHT_COLORS = {
    DIRECTORY: "#745500",
    READ: "#255B83",
    SEARCH: "#62458E",
    SUCCESS: "#236846",
    ERROR: "#9D2F39",
    MUTED: "#635C63",
}


def semantic_color(color, *, light=False):
    return _LIGHT_COLORS.get(color, color) if light else color


def activity_background(color, *, light=False):
    if color == SEARCH:
        return 0xECE2F8 if light else 0x342840
    return 0xDDEEF9 if light else 0x20323E


def prefer_light_panel():
    """Prefer an explicit terminal background, then the desktop preference."""
    background = os.environ.get("COLORFGBG", "").rsplit(";", 1)[-1]
    if background in {"0", "8"}:
        return False
    if background in {"7", "15"}:
        return True
    theme = os.environ.get("GTK_THEME", "").casefold()
    if theme:
        return "dark" not in theme
    gsettings = which("gsettings")
    if gsettings and os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
        try:
            result = subprocess.run(  # noqa: S603 - fixed desktop settings query
                [gsettings, "get", "org.gnome.desktop.interface", "color-scheme"],
                capture_output=True,
                text=True,
                check=False,
                timeout=0.5,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return (
            result.returncode == 0
            and result.stdout.strip().strip("'") == "prefer-light"
        )
    return False
