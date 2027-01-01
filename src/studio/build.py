"""Build a song: uv run python -m studio.build songs/<name> [--only track] [--check]

--only   render just these sections (written to build/<song>/<section>.wav)
--check  score analysis only, no audio
"""
from __future__ import annotations

import argparse
import filecmp
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import soundfile as sf

from . import listen, mix, render, voicevox
from .paths import BUILD, DIST, PROJECT


def _one(mod, out, check):
    sec = importlib.import_module(mod).make()
    log = []
    if sec.marks:
        for i, (bar, _) in enumerate(sec.marks):
            end = sec.marks[i + 1][0] - 1 if i + 1 < len(sec.marks) else sec.bars
            listen.roll(sec, out / f"{sec.name}.roll{i:02d}.png", bar, end)
    else:
        listen.roll(sec, out / f"{sec.name}.roll.png")
    log += [f"   {c}" for c in [*listen.melody(sec), *listen.clashes(sec)[:60]]]
    if check:
        return sec.name, None, "\n".join([f"== {sec.title} ({sec.seconds:.1f} s)", *log])
    if any(p.mix.get("singer") for p in sec.parts) and not voicevox.available():
        raise RuntimeError("This score requires VOICEVOX Core and s0.vvm. See README.md.")
    m, solo, band = mix.mix_section(sec, render.render(sec, mix.needs_stem))
    sf.write(out / f"{sec.name}.wav", m, render.SR, subtype="FLOAT")
    sf.write(out / f"{sec.name}.band.wav", band, render.SR, subtype="FLOAT")
    _note_voices(sec, out / f"{sec.name}.voices.json")
    return sec.name, out / f"{sec.name}.wav", "\n".join([listen.report(sec, m, solo), *log])


def _note_voices(sec, path):
    """Keep the singers of every part. A part whose effects took the voice from a cache of their own names nobody: what was
    known about it stays."""
    old = json.loads(path.read_text()) if path.exists() else {}
    known = {p.name: {"vocal": bool(p.mix.get("vocal")), "singers": p.voices or old.get(p.name, {}).get("singers", [])}
             for p in sec.parts if p.notes}
    path.write_text(json.dumps({k: v for k, v in known.items() if v["singers"]}, ensure_ascii=False, indent=1))


def comment(song, parts, offvocal=False):
    """The comment tag of a version. Every VOICEVOX singer that is heard in it gets a credit, whether song.py names them or not."""
    text = song.COMMENT + (f" / Vocal: {song.VOCAL}" if hasattr(song, "VOCAL") and not offvocal else "")
    heard = sorted({f"VOICEVOX:{s}" for p in parts if not (offvocal and p["vocal"]) for s in p["singers"]})
    missing = [s for s in heard if s not in text]
    return text + (f" / Voices: {', '.join(missing)}" if missing else "")


def _set_aside(name, out):
    """Copy the master that is about to be replaced, with its tags and marks -> the folder, or None if there is no master yet"""
    spare = out / "previous.new"
    shutil.rmtree(spare, ignore_errors=True)
    if not (DIST / f"{name}.wav").exists():
        return None
    spare.mkdir()
    for file in (DIST / f"{name}.wav", DIST / f"{name}.mp3", out / "marks.json"):
        if file.exists():
            shutil.copy2(file, spare)
    return spare


def _keep(spare, name, out):
    """Keep it for studio.ab if the new master sounds different. Building the same again does not push out an older version."""
    if spare and filecmp.cmp(spare / f"{name}.wav", DIST / f"{name}.wav", shallow=False):
        shutil.rmtree(spare)
    elif spare:
        shutil.rmtree(out / "previous", ignore_errors=True)
        spare.rename(out / "previous")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song")
    ap.add_argument("--only", default="")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("MPLCONFIGDIR", str(BUILD / "mpl"))
    t0 = time.time()
    sys.path.insert(0, str(PROJECT))
    pkg = Path(a.song).as_posix().strip("/").replace("/", ".")
    song = importlib.import_module(f"{pkg}.song")
    out = BUILD / song.NAME
    out.mkdir(parents=True, exist_ok=True)
    names = [s for s in song.SECTIONS if not a.only or s in a.only.split(",")]
    with ProcessPoolExecutor(5) as ex:
        res = list(ex.map(_one, [f"{pkg}.{n}" for n in names], [out] * len(names), [a.check] * len(names)))
    for _, _, log in res:
        print(log)
    if a.check:
        return
    if a.only and not all((out / f"{n}{x}").exists() for n in song.SECTIONS for x in (".wav", ".voices.json")):
        print(f"-- {time.time() - t0:.1f} s (partial build)")
        return
    # a complete set of sections is mastered into the deliverables
    secs = [importlib.import_module(f"{pkg}.{n}").make() for n in song.SECTIONS]
    DIST.mkdir(exist_ok=True)
    skip = getattr(song, "SKIP", 0.0)           # seconds trimmed from the front (a silent pickup bar)
    singers = [p for s in secs for p in json.loads((out / f"{s.name}.voices.json").read_text()).values()]
    tags = []
    spare = _set_aside(song.NAME, out)
    versions = [("", "")] + ([(".band", "-offvocal")] if getattr(song, "OFFVOCAL", False) else [])
    for src, suffix in versions[::-1]:
        raw, offs = mix.assemble(secs, [sf.read(out / f"{s.name}{src}.wav")[0] for s in secs])
        offs = [o - skip for o in offs]
        y, gain = mix.master(raw[int(skip * render.SR):], song.LOUDNESS, getattr(song, "CEILING", -1.0))
        wav = DIST / f"{song.NAME}{suffix}.wav"
        tags.append((wav.name, comment(song, singers, bool(suffix))))
        sf.write(wav, y, render.SR, subtype="PCM_24")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-c:a", "libmp3lame", "-b:a", "320k",
                        "-metadata", f"title={song.TITLE}{' (off vocal)' if suffix else ''}", "-metadata", f"artist={song.ARTIST}",
                        "-metadata", f"comment={tags[-1][1]}", wav.with_suffix(".mp3")], check=True)
    render.full_midi(secs, offs, DIST / f"{song.NAME}.mid")
    marks = [(max(0.0, o + s.time((bar - 1) * s.meter)), label) for o, s in zip(offs, secs) for bar, label in (s.marks or [(1, s.title)])]
    (out / "marks.json").write_text(json.dumps(marks, ensure_ascii=False, indent=1))
    _keep(spare, song.NAME, out)
    listen.overview(y, marks, out / "overview.png")
    print(f"== master  {len(y) / render.SR:.1f} s, {mix.lufs(y):.1f} LUFS, balance "
          + "  ".join(f"{k} {v:.1f}" for k, v in listen.balance(y).items()))
    if singers:
        for file, text in tags:
            print(f"   {file}: {text}")
    ends = [o for o, _ in marks[1:]] + [offs[-1] + secs[-1].seconds]
    print(f"   limiter {listen.reduction(gain)}")
    for (o, n), end in zip(marks, ends):
        print(f"   {int(o // 60)}:{o % 60:04.1f}  {n}  | limiter {listen.reduction(gain[int(o * render.SR):int(end * render.SR)])}")
    print(f"-- {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
