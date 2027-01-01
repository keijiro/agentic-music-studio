"""Find the cached sounds that no song of this project needs any more: uv run python -m studio.prune [--delete]

Works out which files in build/stems and build/synth the scores would ask for now, without playing anything, and lists the others.
They come from earlier versions of a part, and can be made again at any time.

--delete   delete them. Refused while something that the scores need is missing: build the songs first.

Never touched: build/voice, whose takes cannot be made again, sounds with a VOICEVOX singer in them, and every file that does not
have a name that the engine gives.
"""
from __future__ import annotations

import argparse
import importlib
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import mix, render, synth
from .paths import PROJECT

STEM, SOUND = (re.compile(rf"(.+)\.[^.]+\.[0-9a-f]{{16}}\.(?:{kinds})") for kinds in ("wav|mid", "npz"))


def songs():
    """The modules of every song in the project: they share the cache"""
    return [".".join(p.parent.relative_to(PROJECT).parts) for p in sorted((PROJECT / "songs").glob("*/song.py"))]


def _section(module):
    """The files that one section asks for, as a build would"""
    out = set()
    for part in importlib.import_module(module).make().parts:
        if not part.heard():
            continue
        part.events()
        stem = render.stem_file(part) if mix.needs_stem(part) else None
        out |= {stem} if stem else set()
        if part.synth:
            try:
                out.add(synth.sound_file(part, stem))
            except synth._Opaque:
                pass                    # plays again in every build, and leaves no file
    return out


def needed(packages):
    """The files that all the songs ask for. Every section gets a fresh process: a song may add to the tables of the engine."""
    modules = [f"{p}.{name}" for p in packages for name in importlib.import_module(f"{p}.song").SECTIONS]
    with ProcessPoolExecutor(5, max_tasks_per_child=1) as ex:
        return set().union(*ex.map(_section, modules))


def _sung(path):
    with np.load(path) as f:
        return "voices" not in f or len(f["voices"]) > 0


def sort(files):
    """-> (unused files, kept because somebody sings in them)"""
    keep, unused, sung = files | {f.with_suffix(".mid") for f in files}, [], []
    for folder, pattern in ((render.CACHE, STEM), (synth.CACHE, SOUND)):
        for path in sorted(folder.iterdir()) if folder.is_dir() else ():
            if pattern.fullmatch(path.name) and path.is_file() and not path.is_symlink() and path not in keep:
                (sung if pattern is SOUND and _sung(path) else unused).append(path)
    return unused, sung


def size(files):
    return sum(f.stat().st_size for f in files) / 1e9


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--delete", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(PROJECT))
    packages = songs()
    if not packages:
        raise SystemExit(f"There are no songs in {PROJECT}")
    files = needed(packages)
    missing, (unused, sung) = sorted(f for f in files if not f.exists()), sort(files)
    print(f"{PROJECT}: {', '.join(p.partition('.')[2] for p in packages)}")
    there = files - set(missing)
    print(f"   needed  {len(there)} files, {size(there):.2f} GB" + (f", and {len(missing)} not made yet" if missing else ""))
    print(f"   unused  {len(unused)} files, {size(unused):.2f} GB")
    groups = Counter()
    for f in unused:
        groups[f"{f.parent.name}/{(STEM if f.suffix != '.npz' else SOUND).fullmatch(f.name)[1]}"] += f.stat().st_size / 1e9
    for name, gigabytes in groups.most_common(12):
        print(f"      {gigabytes:6.2f} GB  {name}")
    if sung:
        print(f"   kept    {len(sung)} unused files with a singer in them, {size(sung):.2f} GB")
    if args.delete and missing:
        raise SystemExit(f"-- nothing deleted: build the songs first. Missing: {', '.join(f.name for f in missing[:5])}"
                         + (" ..." if len(missing) > 5 else ""))
    if args.delete:
        for f in unused:
            f.unlink()
        print(f"-- deleted {len(unused)} files")
    elif unused:
        print("-- nothing deleted. --delete removes the unused files")


if __name__ == "__main__":
    main()
