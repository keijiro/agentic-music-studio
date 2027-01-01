"""Old against new, for the ear: the same places of two mixes in turn, at the same loudness, in one file.

    uv run python -m studio.ab songs/<name> [--at サビ1,1:31] [--before FILE] [--after FILE] [--seconds 8] [--count 5]

A is the master that the last builds replaced (build/<name>/previous), B is the one in dist/. Any other two WAV files can be named.
Without --at it takes the places that differ the most. Sections are matched by their labels in marks.json, next to the file, so the
song may have become longer or shorter. Writes build/<name>/ab.wav and ab.mp3, and prints what is heard when.
"""
from __future__ import annotations

import argparse
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from . import listen
from .mix import db, lufs
from .paths import BUILD, DIST, PROJECT
from .render import SR

PAUSE, BREAK = 0.25, 0.9        # seconds of silence between A and B, and before the next place
HOP = 2400
SAME = 0.05                     # dB: a smaller difference than this is none


def clock(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def sections(marks, seconds):
    """[(start, label), ...] -> {(label, how many of that name came before): (start, end)}"""
    out, seen = {}, {}
    for (a, label), b in zip(marks, [m[0] for m in marks[1:]] + [seconds]):
        seen[label] = seen.get(label, -1) + 1
        out[label, seen[label]] = (a, b)
    return out


def profile(x):
    """The level in dB of 24 bands in the centre and at the sides, every 50 ms"""
    f, _, z = signal.stft(np.stack([x.mean(axis=1), (x[:, 0] - x[:, 1]) / 2]), SR, nperseg=4096, noverlap=4096 - HOP)
    edges = np.searchsorted(f, np.geomspace(40, 16000, 25))
    p = np.stack([(np.abs(z[:, a:max(b, a + 1)]) ** 2).mean(axis=1) for a, b in zip(edges, edges[1:])], axis=1)
    return 10 * np.log10(p.reshape(48, -1).T + 1e-12)


def difference(a, b):
    """Two profiles of the same place -> how far they are apart in every frame, in dB, whatever their loudness is"""
    floor = max(a.max(), b.max()) - 60
    d = np.maximum(b, floor) - np.maximum(a, floor)
    loud = np.maximum(a, b) > floor + 20
    return np.abs(d - (np.median(d[loud]) if loud.any() else 0)).mean(axis=1)


def places(old, new, before, after, seconds, count):
    """The `count` sections that differ the most -> [(start in old, start in new, label, difference)] in the order of the song"""
    a, b, out = profile(old), profile(new), []
    for key in after.keys() & before.keys():
        (s, e), (u, v) = before[key], after[key]
        i, j, n = round(s * SR / HOP), round(u * SR / HOP), round(min(e - s, v - u) * SR / HOP)
        n = min(n, len(a) - i, len(b) - j)
        if n < 1:
            continue
        d, w = difference(a[i:i + n], b[j:j + n]), min(n, round(seconds * SR / HOP))
        means = np.convolve(d, np.ones(w) / w, "valid")
        k = int(np.argmax(means))
        out.append((s + k * HOP / SR, u + k * HOP / SR, key[0], float(means[k])))
    return sorted(sorted((p for p in out if p[3] > SAME), key=lambda p: -p[3])[:count], key=lambda p: p[1])


def find(at, before, after):
    """Labels and times of the new version -> [(start in old, start in new, label, None)]"""
    out = []
    for word in filter(None, (w.strip() for w in at.split(","))):
        if re.fullmatch(r"\d+:\d\d(\.\d+)?", word):
            t = int(word.split(":")[0]) * 60 + float(word.split(":")[1])
            key = next((k for k, (a, b) in after.items() if a <= t < b), None)
            out.append((before[key][0] + t - after[key][0] if key in before else t, t, key[0] if key else "", None))
            continue
        keys = [k for k in after if k[0] == word]
        if not keys:
            raise SystemExit(f"There is no {word!r}. Sections: " + ", ".join(f"{k[0]} {clock(a)}" for k, (a, _) in after.items()))
        if not any(k in before for k in keys):
            raise SystemExit(f"{word!r} is new: the old version has nothing to compare it with")
        out += [(before[k][0], after[k][0], word, None) for k in keys if k in before]
    return out


def pair(old, new, s, u, seconds):
    """The two excerpts at the loudness of the softer one, with soft edges -> A, B, and by how many dB B was louder"""
    n = min(round(seconds * SR), len(old) - round(s * SR), len(new) - round(u * SR))
    if n < SR // 2:
        raise SystemExit(f"{clock(u)} is too close to the end of the song")
    clips = [x[round(t * SR):][:n].copy() for x, t in ((old, s), (new, u))]
    loud = [lufs(c) for c in clips]
    for c, level in zip(clips, loud):
        c *= db((min(loud) - level if min(loud) > -50 else 0) - 0.5)
        c[:720] *= np.linspace(0, 1, 720)[:, None]
        c[-4800:] *= np.linspace(1, 0, 4800)[:, None]
    return *clips, loud[1] - loud[0]


def _marks(wav, fallback):
    path = wav.parent / "marks.json"
    return json.loads((path if path.exists() else fallback).read_text())


def _comment(wav):
    """The credits in the MP3 file next to a master"""
    mp3 = wav.with_suffix(".mp3")
    if not mp3.exists():
        return ""
    ask = ["ffprobe", "-v", "error", "-show_entries", "format_tags=comment", "-of", "json", mp3]
    return json.loads(subprocess.run(ask, check=True, capture_output=True, text=True).stdout).get("format", {}).get("tags", {}).get("comment", "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song")
    ap.add_argument("--at", default="", help="labels of sections, and times of the new version, separated by commas")
    ap.add_argument("--before", type=Path)
    ap.add_argument("--after", type=Path)
    ap.add_argument("--seconds", type=float, default=8)
    ap.add_argument("--count", type=int, default=5)
    args = ap.parse_args()
    sys.path.insert(0, str(PROJECT))
    song = importlib.import_module(f"{Path(args.song).as_posix().strip('/').replace('/', '.')}.song")
    out = BUILD / song.NAME
    files = [args.before or out / "previous" / f"{song.NAME}.wav", args.after or DIST / f"{song.NAME}.wav"]
    for f in files:
        if not f.exists():
            raise SystemExit(f"{f} does not exist. Every build keeps the master that it replaces; any other one can be named with --before.")
    old, new = (sf.read(f, always_2d=True) for f in files)
    if {old[1], new[1]} != {SR}:
        raise SystemExit(f"Both files need a sampling rate of {SR} Hz")
    old, new = old[0], new[0]
    here = out / "marks.json"
    before, after = (sections(_marks(f, here), len(x) / SR) for f, x in zip(files, (old, new)))
    print(f"A  {files[0]}\nB  {files[1]}")
    for only, names in (("A", before.keys() - after.keys()), ("B", after.keys() - before.keys())):
        if names:
            print(f"   only in {only}: {', '.join(sorted(k[0] for k in names))}")
    chosen = find(args.at, before, after) if args.at else places(old, new, before, after, args.seconds, args.count)
    if not chosen:
        print("-- the two sound the same")
        return
    clips, t = [], 0.0
    for s, u, label, far in chosen:
        a, b, louder = pair(old, new, s, u, args.seconds)
        x, y = listen.balance(a), listen.balance(b)
        bands = "  ".join(f"{k} {y[k] - x[k]:+.1f}" for k in x if abs(y[k] - x[k]) >= 0.3)
        print(f"   A {clock(t)}  B {clock(t + len(a) / SR + PAUSE)}  {label} ({clock(u)})  B was {louder:+.1f} dB"
              + (f", differs by {far:.1f} dB" if far else "") + (f" | {bands}" if bands else ""))
        clips += [a, np.zeros((round(PAUSE * SR), 2)), b, np.zeros((round(BREAK * SR), 2))]
        t += 2 * len(a) / SR + PAUSE + BREAK
    out.mkdir(parents=True, exist_ok=True)
    wav = out / "ab.wav"
    sf.write(wav, np.vstack(clips[:-1]), SR, subtype="PCM_24")
    credits = [c for c in (_comment(f) for f in files[::-1]) if c] or [song.COMMENT + (f" / Vocal: {song.VOCAL}" if hasattr(song, "VOCAL") else "")]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-c:a", "libmp3lame", "-b:a", "320k",
                    "-metadata", f"title={song.TITLE} (A: before, B: after)", "-metadata", f"artist={song.ARTIST}",
                    "-metadata", f"comment={' / A: '.join(dict.fromkeys(credits))}", wav.with_suffix(".mp3")], check=True)
    print(f"-- {wav.with_suffix('.mp3')}, {clock(t - BREAK)}")


if __name__ == "__main__":
    main()
