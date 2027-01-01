"""Finds patches of Surge XT by what they are called and by how they sound.

    uv run python -m studio.surge bass pitch=-12 attack=..10 tail=..0.3 sort=bright
    uv run python -m studio.surge "Basses/Squared" [filter]         one patch, or an .fxp file: its sound and its parameters

Words have to be in the name, the author or the comment of a patch. Columns take a value or a range, with either end left out:

pitch      semitones between the written and the sounding note. octave=1 in surge(...) makes up for -12.
           Where two octaves are about as strong, the other one can lead on another key: check the melody by ear
sub        the same for a weaker tone below it, if there is one
attack     milliseconds until half of the full level. Play a slow patch early: push= about -0.6 times as much
held       dB that are left at the end of a note of 1.5 seconds: near 0 for an organ, -30 for a plucked string
tail       seconds until a released note has fallen by 40 dB; 4 means four or more
bright     centre of the spectrum in Hz, for a C4
width      percent of the energy at the sides: 0 is mono
touch      dB between the velocities 50 and 100: near 0 for a patch that ignores them
voices     poly, or mono: then a chord loses all notes but one
plays      sequence, if a held note changes its pitch by itself, or pulse, if its level comes back (an echo does that too).
           Only clear cases are marked: listen to a patch before you rely on an empty column

Every patch plays a C4 for this, once: it takes a minute or two, and the table is kept beside the patches.
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from html import unescape
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import uniform_filter1d

from . import surge
from .render import SR

TAKE = 1                    # raise it when the measurements change
COLUMNS = "pitch sub attack held tail bright width touch voices plays".split()
START, HOLD, SOFT, END = 0.1, 1.5, 5.6, 6.1     # seconds: the note, its length, a second one at half the velocity, the end
HOP = SR // 1000


# ---- measuring ---------------------------------------------------------------------------------------------
def _job():
    at = lambda t: round(t * SR / surge.BLOCK)
    return {"position": -2 * START, "blocks": at(END), "set": {"polylimit": 64},
            "events": [(0, "tempo", 120, 0), (at(START), "on", 60, 100), (at(START + HOLD), "off", 60, 0),
                       (at(SOFT), "on", 60, 50), (at(SOFT + 0.3), "off", 60, 0)]}


def _repeats(x):
    """-> how well a sound agrees with itself after 0, 1, 2... samples (1 is perfectly), and its spectrum. None for silence"""
    n, x = len(x), x - x.mean()
    if np.abs(x).max() < 1e-5:
        return None
    sound, window = (np.abs(np.fft.rfft(w, 2 * n)) ** 2 for w in (x * np.hanning(n), np.hanning(n)))
    after, fade = (np.fft.irfft(w)[:min(3200, n // 3)] for w in (sound, window))
    return after / fade * fade[0] / after[0], sound / sound.sum()


def _periods(ac, spectrum, sure=0.5):
    """-> samples after which the main tone repeats, and the lowest one. None for a noise.
    A sound as a whole repeats with its lowest tone. The main tone is the highest one that four fifths of the energy agree with.
    What is lower than a tone never agrees with it, although it has hardly moved after such a short time."""
    top = np.flatnonzero((ac[1:-1] > ac[:-2]) & (ac[1:-1] >= ac[2:])) + 1
    top = top[top > 4]
    if not len(top) or ac[top].max() < sure:
        return None
    turns, best = np.arange(len(spectrum)) / (2 * len(spectrum) - 2), ac[top].max()

    def agrees(i):
        k = np.searchsorted(turns, 0.8 / i)
        return ac[i] - (spectrum[:k] * np.maximum(np.cos(2 * np.pi * turns[:k] * i), 0)).sum() > 0.6 * best

    tones = [i for i in top[ac[top] > 0.6 * best] if agrees(i)]
    if not tones:
        return None
    out = []
    for i in (tones[0], next((i for i in tones if ac[i] > 0.93 * best), tones[0])):
        near = top[(top >= i) & (top < 1.45 * i)]           # a strong overtone makes smaller tops just before the right one
        i = near[np.argmax(ac[near])]
        a, b, c = ac[i - 1:i + 2]
        out.append(float(i + 0.5 * (a - c) / (a - 2 * b + c)))
    return out


def _pitch(x):
    """-> semitones from C4, of the main tone and of a weaker one below it, or None"""
    repeats = _repeats(x)
    periods = repeats and _periods(*repeats)
    if not periods:
        return None, None
    main, low = (round(float(12 * np.log2(SR / p / 261.6256)), 1) + 0.0 for p in periods)
    return main, low if low < main - 1 else None


def _melody(note):
    """How many times the pitch of a note changes from one sixteenth to the next. It does where neither sound repeats with the
    period of the other: an overtone that comes forward, or an octave, still fits the old one."""
    sounds = [_repeats(note[round((t + 0.005) * SR):round((t + 0.12) * SR)]) for t in np.arange(0, HOLD, 0.125)]
    sounds = [(s[0], _periods(*s, 0.8)) for s in sounds if s]
    fits = lambda ac, period: ac[round(period * 0.985):round(period * 1.015) + 2].max() > 0.7
    return sum(not fits(a, q[1]) and not fits(b, p[1]) for (a, p), (b, q) in zip(sounds, sounds[1:]) if p and q)


def _swells(level):
    """How many times a level rises by more than 6 dB, after it has fallen as much"""
    n, low, high, falling = 0, level[0], level[0], False
    for v in level[::5]:
        if falling:
            low = min(low, v)
            if v > low + 6:
                n, high, falling = n + 1, v, False
        else:
            high = max(high, v)
            if v < high - 6:
                low, falling = v, True
    return n


def measure(y):
    """The sound of _job, as (n, 2) -> {column: value}, or {} for silence"""
    level = 10 * np.log10(np.maximum(uniform_filter1d((y ** 2).mean(axis=1), 5 * HOP)[::HOP], 1e-18))       # every millisecond
    on, off, soft = (round(t * 1000) for t in (START, START + HOLD, SOFT))
    top = level[on:off].max()
    if not np.isfinite(y).all() or top < -70:
        return {}
    attack = int(np.argmax(level[on:off] > top - 6.02))
    a = min(round((START + attack / 1000 + 0.03) * SR), round((START + HOLD - 0.4) * SR))
    pitch, low = _pitch(y[a:a + round(0.35 * SR)].mean(axis=1))
    note = y[round(START * SR):round((START + HOLD) * SR)]
    spectrum = np.abs(np.fft.rfft(note * np.hanning(len(note))[:, None], axis=0)) ** 2
    bright = (spectrum.sum(axis=1) * np.fft.rfftfreq(len(note), 1 / SR)).sum() / spectrum.sum()
    side, whole = ((note[:, 0] - note[:, 1]) ** 2).sum(), 2 * (note ** 2).sum()
    after = np.flatnonzero(level[off:soft - 20] > top - 40)
    loud, quiet = level[on:on + 300].max(), level[soft:soft + 300].max()

    melody = _melody(note.mean(axis=1))
    swells = _swells(uniform_filter1d(np.maximum(level[on + attack:off], top - 40), 20))
    return dict(pitch=pitch, sub=low, attack=attack, held=round(float(max(-60, level[off - 200:off].max() - top))),
                tail=round(float(min(4.0, (after[-1] + 1) / 1000)), 2) if len(after) else 0.0, bright=round(float(bright)),
                width=round(float(100 * side / whole)), touch=round(float(loud - quiet)),
                plays="sequence" if melody > 2 else "pulse" if swells > 2 else "")


def _facts(content):
    """What the file itself says: the author, the comment, and whether chords can be played"""
    meta = re.search(rb"<meta\b[^>]*>", content)
    meta = dict(re.findall(r'(\w+)="([^"]*)"', meta[0].decode("utf-8", "replace"))) if meta else {}
    value = lambda name: float((re.search(rf'<{name} type="\d" value="([^"]+)"'.encode(), content) or [0, 0])[1])
    scenes = "ab" if value("scenemode") else "ab"[int(value("scene_active"))]
    memory = any(value(f"{s}_osc{o}_type") == 11 and 4 <= value(f"{s}_osc{o}_param0") <= 8 and not value(f"{s}_mute_o{o}")
                 for s in scenes for o in (1, 2, 3))            # Alias, playing what happens to be in the memory
    return dict(author=unescape(meta.get("author", "")), comment=unescape(meta.get("comment", "")),
                voices="mono" if all(value(f"{s}_polymode") for s in scenes) else "poly", repeats=not memory)


def look(patches, quiet=False):
    """-> [{column: value} for every patch]. patches: names, or the bytes of files"""
    try:
        sounds = [np.load(io.BytesIO(data)).T.astype(float) for data in surge.run([(patch, _job()) for patch in patches], quiet)]
    except RuntimeError:
        if len(patches) == 1:
            if not quiet:
                raise
            sounds = [np.zeros((SR * 7, 2))]
        else:                                                   # one of them is broken: find out which
            half = len(patches) // 2
            return look(patches[:half], quiet) + look(patches[half:], quiet)
    files = [patch if isinstance(patch, bytes) else surge.find(patch).read_bytes() for patch in patches]
    return [measure(y) | _facts(file) for file, y in zip(files, sounds)]


def _look(patches):
    return look(patches, quiet=True)


def table():
    """-> {name: {column: value}} for all patches, measured the first time"""
    path = surge.FOLDER / f"measured-{TAKE}.json"
    if path.exists():
        return json.loads(path.read_text())
    names = list(surge.patches())
    if not names:
        surge._require()
    print(f"measuring {len(names)} patches, once", file=sys.stderr, flush=True)
    start, size = time.time(), 16
    groups = [names[i:i + size] for i in range(0, len(names), size)]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) * 3 // 4)) as ex:
        rows = dict(zip(names, (row for rows in ex.map(_look, groups) for row in rows), strict=True))
    with TemporaryDirectory(dir=surge.FOLDER) as tmp:
        new = Path(tmp) / path.name
        new.write_text(json.dumps(rows, ensure_ascii=False, indent=0))
        new.replace(path)
    print(f"done in {time.time() - start:.0f} s: {path}", file=sys.stderr, flush=True)
    return rows


# ---- finding -----------------------------------------------------------------------------------------------
def _condition(column, text):
    """bright=800.. -> a test for a row"""
    if column not in COLUMNS:
        raise ValueError(f"there is no column {column!r}, only {', '.join(COLUMNS)}")
    if column in ("voices", "plays"):
        return lambda row: row.get(column, "") == ("" if text in ("", "no") else text)
    low, dots, high = text.partition("..")
    try:
        low, high = float(low or "-inf"), float((high or "inf") if dots else low)
    except ValueError:
        raise ValueError(f"{column} takes a number or a range like 10..20, ..20 or 10.., not {text!r}") from None
    slack = 0.5 if column in ("pitch", "sub") else 0
    return lambda row: row.get(column) is not None and low - slack <= row[column] <= high + slack


def search(rows, words):
    """-> [(name, row), ...] of those that fit all words and conditions. Silent patches never do."""
    tests, order = [lambda row: "attack" in row], None
    texts = []
    for word in words:
        column, equals, value = word.partition("=")
        if not equals:
            texts.append(word.lower())
        elif column == "sort":
            _condition(value.lstrip("-"), "" if value in ("voices", "plays") else "0")
            order = value
        else:
            tests.append(_condition(column, value))
    found = [(name, row) for name, row in rows.items()
             if all(t in f"{name} {row['author']} {row['comment']}".lower() for t in texts) and all(test(row) for test in tests)]
    if order:
        key = order.lstrip("-")
        found = [r for r in found if r[1][key] is not None]
        found.sort(key=lambda r: r[1][key], reverse=order.startswith("-"))
    return found


def line(name, row):
    text = lambda column, form: "" if row[column] is None else format(row[column], form)
    return (f"{name:<48} {text('pitch', '+z.0f'):>5} {text('sub', '+z.0f'):>4} {row['attack']:>6} {row['held']:>6} {row['tail']:>5.1f} "
            f"{row['bright']:>6} {row['width']:>5} {row['touch']:>5} {row['voices']:<6} {row['plays']}"
            + ("" if row["repeats"] else "  (may differ in every build)")).rstrip()


HEAD = f"{'':<48} pitch  sub attack   held  tail bright width touch voices plays"


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        sys.exit(__doc__)
    try:
        file = args[0].endswith(".fxp")
        if file or surge.available() and args[0] in surge.patches():
            patch = Path(args[0]).read_bytes() if file else args[0]
            [row] = look([patch])
            silent = "silent: it may need an audio input, the pressure of an MPE keyboard or another key"
            print(f"{HEAD}\n{line(args[0], row) if 'attack' in row else silent}")
            print(" / ".join(filter(None, (row["author"], row["comment"]))) + "\n")
            for name, p in json.loads(surge.run([(patch, {})])[0]).items():
                if len(args) < 2 or args[1].lower() in f"{name} {p['label']}".lower():
                    print(f"{name:<22} {p['value']:>9.3f}   {p['low']:g} to {p['high']:g}".ljust(60) + f"{p['label']}: {p['shown']}")
            return
        limit = next((int(a[6:]) for a in args if a.startswith("limit=")), 40)
        words = [a for a in args if not a.startswith("limit=")]
        found = search(table(), words)
        if not found and len(words) == 1 and "/" in words[0]:
            surge.find(words[0])                                # a name with a mistake: says what is close to it
    except (OSError, RuntimeError, ValueError) as e:
        sys.exit(str(e))
    print(HEAD)
    for name, row in found[:limit]:
        print(line(name, row))
    print(f"{len(found)} patches" + (f", the first {limit}. Narrow it down, or add limit={len(found)}" if len(found) > limit else ""))


if __name__ == "__main__":
    main()
