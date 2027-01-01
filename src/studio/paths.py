"""Where things live: the song project, its build products, and the instruments shared between projects."""
from __future__ import annotations

import os
from pathlib import Path


def find_project(start: Path) -> Path:
    """The nearest folder at or above start that holds a pyproject.toml and songs/, or start itself."""
    for folder in (start, *start.parents):
        if (folder / "pyproject.toml").is_file() and (folder / "songs").is_dir():
            return folder
    return start


def asset(project: Path, home: Path, name: str) -> Path:
    """A project may keep its own copy of the instruments; otherwise the shared one is used."""
    local = project / name
    return local if local.exists() else home / name


PROJECT = find_project(Path.cwd().resolve())
HOME = Path(os.environ.get("STUDIO_HOME") or "~/.local/share/agentic-music-studio").expanduser().resolve()
BUILD = PROJECT / "build"
DIST = PROJECT / "dist"
# What Part(font=...) and Section(font=...) can name. The first one is the default.
FONTS = {"gugs": asset(PROJECT, HOME, "soundfonts/GeneralUser-GS.sf2"), "sgm": asset(PROJECT, HOME, "soundfonts/SGM-V2.01.sf2")}
SF2 = FONTS["gugs"]
VOICEVOX = asset(PROJECT, HOME, "voicevox")
