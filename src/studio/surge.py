"""Surge XT as an instrument: its patches, for Part(synth=...).

    from studio.surge import surge

    s.part("bass", (0, 38), synth=surge("Basses/Squared", octave=1, fx="inserts"), level=-9, rev=0)

A patch is named like its file, without the library: "Category/Name" for those of Surge, "Author/Category/Name" for the others. A
patch of the song is given as a Path: surge(Path(__file__).with_name("warm.fxp")). `python -m studio.surge "Basses/Squared"` lists
the parameters of a patch, with their values and ranges.

octave: many patches sound one or two octaves below the written note, most basses among them. This is added to the keys.
fx: what is heard of the effects inside of the patch: "all", "no sends", "inserts" (only those of the two scenes) or "none"
set: {"a.filter1.cutoff": 12, ...}   move: {"a.filter1.cutoff": [(beat, value), ...], ...}, straight lines between the points
sync: ["a.lfo1.rate", ...], parameters that follow the tempo from now on. A rate of 1 is then a quarter note and 2 an eighth; a time,
like that of a delay, of -1 a quarter and -2 an eighth
mod: [("slfo1", "a.filter1.cutoff", depth), ...] with a depth from -1 to 1. The sources are the ms_ constants of surgepy
seed: another one gives other random phases, drifts and noises. The same one gives the same sound in every build.

Notes, bends, pedal and controllers arrive as the SoundFont would get them, to the nearest 32 samples. The curve of expr=True is
applied to the volume afterwards, since controller 11 does nothing in most patches. What controller 1 does is up to the patch, so
vib=... may do something else than a vibrato.

Surge runs in a process of its own, with a Python of its own, both installed by surge/setup.sh: see README.md.
"""
from __future__ import annotations

import difflib
import inspect
import io
import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .paths import HOME, PROJECT, asset
from .render import PRE, SR
from .synth import along, ease

VERSION = "1.4.2-1"         # of Surge XT, and of our changes to it. The same as in surge/setup.sh
FOLDER = asset(PROJECT, HOME, f"surge/{VERSION}")
LIBRARIES = ("patches_factory", "patches_3rdparty")
WORKER = Path(__file__).with_name("surge_worker.py")
FX = {"all": 0, "no sends": 1, "inserts": 2, "none": 3}
BLOCK = 32                  # samples; Surge takes notes and changes only in between
STEP = 16                   # blocks between two values of a changing tempo


# ---- patches -----------------------------------------------------------------------------------------------
def available():
    return (FOLDER / "venv/bin/python").exists()


def _require():
    if not available():
        raise RuntimeError(f"This score requires Surge XT {VERSION}, which is not in {FOLDER}. See README.md.")


def patches():
    """-> {name: file}"""
    return {f.relative_to(root).with_suffix("").as_posix(): f
            for root in (FOLDER / "data" / name for name in LIBRARIES) for f in sorted(root.rglob("*.fxp"))}


def find(name):
    """The file of a patch"""
    for library in LIBRARIES:
        file = FOLDER / "data" / library / f"{name}.fxp"
        if file.exists():
            return file
    close = difflib.get_close_matches(name, patches(), 5, 0.5)
    raise ValueError(f"Surge XT has no patch {name!r}" + (f"; close to it: {', '.join(map(repr, close))}" if close else ""))


# ---- the worker --------------------------------------------------------------------------------------------
def _run(patch, job):
    """Give a job to a new process -> the content of the file that it wrote"""
    _require()
    with TemporaryDirectory(prefix="studio-surge-") as tmp:
        out, file = Path(tmp) / "out", Path(tmp) / "patch.fxp"
        if isinstance(patch, bytes):
            file.write_bytes(patch)
        else:
            file = find(patch)
        job = {"patch": str(file), "out": str(out), "seed": 5, "set": {}, "sync": [], "mod": [], **job}
        # A user folder for this process alone: no settings of the user, and no database that several processes fight over
        env = os.environ | {"SURGE_DATA_HOME": str(FOLDER / "data"), "CFFIXED_USER_HOME": tmp}
        done = subprocess.run([FOLDER / "venv/bin/python", "-I", "-B", WORKER],
                              input=json.dumps(job), env=env, text=True, capture_output=True)
        title = f"Surge XT, {patch if isinstance(patch, str) else 'a patch of the song'}"
        if done.returncode:
            raise RuntimeError(f"{title}: {(done.stderr.strip() or f'exit code {done.returncode}')[-1500:]}")
        for text in done.stdout.splitlines()[:3]:
            print(f"!! {title}: {text}")
        return out.read_bytes()


def _changes(values):
    """-> (index, value) of the first one and of all that differ from the one before"""
    last = None
    for i, v in enumerate(values):
        if v != last:
            yield i, v
            last = v


def schedule(part, n, octave=0, move=None):
    """What happens in which block -> [(block, kind, a, b), ...]"""
    sec = part.section
    out = [(i * STEP, 0, "tempo", v, 0)
           for i, v in _changes(round(sec.bpm(b), 4) for b in sec.beat(np.arange(0, n, STEP * BLOCK) / SR - PRE))]
    for name, points in (move or {}).items():
        out += [(2 * i, 1, "move", name, v) for i, v in _changes(along(sec, n, points)[::2 * BLOCK].round(5).tolist())]
    out += [(0, 2, "cc", c, v) for c, v in part.static_cc.items() if c != 11]
    for t, order, kind, a, b in part.events():
        if kind == "cc" and a == 11:
            continue                            # see _swell
        if kind in ("on", "off"):
            a = max(0, min(127, a + 12 * octave))
        out.append((max(0, round((t + PRE) * SR / BLOCK)), 3 + order, kind, a, b))
    return [(block, *what) for block, _, *what in sorted(out, key=lambda e: e[:2])]


def _swell(part, n):
    """The curve of controller 11 as a gain, with the square law of General MIDI"""
    points = [(t + PRE, b) for t, _, kind, a, b in part.events() if kind == "cc" and a == 11]
    if not points:
        return np.ones(n)
    return (np.interp(np.arange(n) / SR, *zip(*points)) / 127) ** 2


# ---- the instrument ----------------------------------------------------------------------------------------
def play(part, n, patch, *, octave=0, fx="all", set={}, move={}, sync=(), mod=(), seed=5):
    """The instrument itself, for functions of the song that go on working with its sound. patch: a name, or the bytes of a file"""
    if isinstance(patch, Path):
        raise TypeError("play takes the content of a patch, patch.read_bytes(), so that the cache can see it change")
    always = {"polylimit": 64, "fx_bypass": FX[fx]} | {f"{s}.pbrange_{d}": part.bendrange for s in "ab" for d in ("up", "dn")}
    job = {"seed": seed, "set": always | dict(set), "sync": list(sync), "mod": list(mod), "blocks": -(-n // BLOCK),
           "position": part.section.beat(-PRE), "events": schedule(part, n, octave, move)}
    y = np.load(io.BytesIO(_run(patch, job)))[:, :n].T.astype(float)
    rest, peak = np.abs(y[-SR // 20:]).max(), np.abs(y).max()
    if rest > peak * 1e-3 and peak > 0:
        print(f"!! {part.section.name}/{part.name}: Surge still sounds at the end of the stem and is faded out")
        y[-SR:] *= ease((n - np.arange(n - SR, n)) / SR)[:, None]
    return y * _swell(part, n)[:, None]


def surge(patch, **arguments):
    """A patch as an instrument -> what Part takes as its synth. The arguments are explained at the top of this file."""
    inspect.signature(play).bind(None, 0, patch, **arguments)       # complain about a wrong one at once
    if arguments.get("fx", "all") not in FX:
        raise ValueError(f"fx is one of {', '.join(map(repr, FX))}, not {arguments['fx']!r}")
    if isinstance(patch, Path):
        patch = patch.read_bytes()
    elif available():
        find(patch)
    return partial(play, patch=patch, **arguments)


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit('usage: uv run python -m studio.surge "Category/Name" [filter]      (or the path of an .fxp file)')
    try:
        rows = json.loads(_run(Path(sys.argv[1]).read_bytes() if sys.argv[1].endswith(".fxp") else sys.argv[1], {}))
    except (OSError, RuntimeError, ValueError) as e:
        sys.exit(str(e))
    for name, p in rows.items():
        if len(sys.argv) < 3 or sys.argv[2].lower() in f"{name} {p['label']}".lower():
            print(f"{name:<22} {p['value']:>9.3f}   {p['low']:g} to {p['high']:g}".ljust(60) + f"{p['label']}: {p['shown']}")


if __name__ == "__main__":
    main()
