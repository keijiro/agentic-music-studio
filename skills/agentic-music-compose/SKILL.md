---
name: agentic-music-compose
description: Compose, arrange, sing, mix and render music as Python scores with the agentic-music-studio package (GeneralUser GS and SGM instruments, synthesizers written in Python, Surge XT patches, VOICEVOX vocals). Use when starting a new song project, writing or editing songs/<name>/ modules, reading studio.build reports, or fixing the arrangement, vocals or mix of such a song.
---

# Composing with agentic-music-studio

A song is a small Python project that depends on the `studio` package. You write the score, build it, and judge the
result from reports and pictures, because you cannot hear it.

## The installed package is the specification

Each song pins its own version of the engine, and this skill may be newer than that version. Look up notation, arguments
and defaults in the package the project has installed, never from memory:

```sh
uv run python -c "import studio; print(studio.__path__[0])"
```

- `score.py`: notation (module docstring), `Section`, `Part` and its `mel`, `grid`, `roll`, `curve`, `pedal`
- `harmony.py`: the chord qualities that exist (`Q`), `voicing`, `walk`, `transpose`
- `patterns.py`: accompaniment from the chart: chord rhythms, bass lines, arpeggios, held chords, drums (newer versions)
- `mix.py`: EQ bands, effects, reverb `SPACES`; `voicevox.py`: `SINGERS`; `tuning.py`: the manner of a singer (newer versions)
- `instruments.py`: synthesized instruments (supersaws, 808, drums, risers, a voice sampler); `synth.py`: the blocks to write your own. Older
  versions lack them
- `surge.py`: the patches of Surge XT, and `surge_table.py`: the search for them (newer versions; installed separately)
- `build.py`: options, and the names it reads from `song.py`

Do not edit the installed copy. If the engine itself needs a change, make it in the engine repository, commit, and move the
song's pinned `rev`. That can change how the song sounds, so tell the user.

Rules that belong to one song go into that project's own CLAUDE.md or AGENTS.md. Read it first if there is one.

## Starting a song project

1. The engine repository is two levels above the real path of this skill folder (`realpath` it; it is usually reached
   through a symlink). The dependency URL is
   `https://github.com/keijiro/agentic-music-studio`. Pin a tag, or the full hash of a commit that has been pushed; for an
   unpushed one use `file://<path>` and tell the user that the song builds only on this machine.
2. Follow "曲のプロジェクト" in the engine's README for `pyproject.toml`, `song.py` and `track.py`.
   Ignore `.venv/`, `build/`, `dist/` and `__pycache__/` in git.
3. The instruments are looked up in the project, then in `$STUDIO_HOME` (default `~/.local/share/agentic-music-studio`).
   If they are missing, the README's "セットアップ" has the steps. The VOICEVOX download asks for consent to its terms:
   leave that to the user.
4. Run `uv sync`, then a `--check` build.

## Workflow

1. **Plan before writing notes**: form with bar numbers, key and tempo, chord chart, motif, and which parts play where.
   Keep tune, words and changes in `material.py` and the arrangement in `track.py`. Writing everything in C and transposing
   block by block (`harmony.transpose`, `harmony.shift` for a whole chart, `tr=`) makes
   key changes cheap.
2. **Check**: `uv run python -m studio.build songs/<name> --check` takes seconds and renders no audio. Fix bar-line and lyric
   count errors, then read the clash report.
3. **Audition** new patches: `uv run python -m studio.audition songs/<name>`. Those of Surge XT are measured already:
   `uv run python -m studio.surge "<patch>"`.
4. **Build**, with `--only <section>` while a song of several sections is in progress. Stems and sung phrases are cached, so
   a mix change is much faster than the first build.
5. **Look and read**: the piano rolls in `build/<song>/`, then `overview.png` for the loudness arc, the joins, and constant
   horizontal lines (ringing resonances).
6. **Report** what you measured and what you could not judge. Ask the user to listen, and name the times worth checking.

When the user asks for a change, let them compare. `uv run python -m studio.ab songs/<name>` writes `build/<song>/ab.mp3`: the
places that differ the most, old (A) and new (B) in turn at the same loudness. Pass on the times and labels that it prints, and
say what to listen for. `--at <label>,<m:ss>` chooses the places. Only the last different master is kept, in
`build/<song>/previous/`. Before a change that takes several builds, copy the version that the user knows to a folder of its
own: the WAV and the MP3 from `dist/`, and `build/<song>/marks.json`. Then name its WAV with `--before`. Versions of the engine
without `studio.ab` keep nothing, so copy `dist/` there.

The caches grow by gigabytes while a song is written. `uv run python -m studio.prune` (newer versions) lists the files that the
scores no longer use. Show the user the list, and delete them (`--delete`) only when they agree. Never clean `build/` by hand:
`build/voice/` holds takes that cannot be made again.

## Reading the report

- `... is outside <chord>`: a long note against the written chord. Usually a real mistake, in the note or in the chart.
- `rub`: a semitone or minor ninth between parts. Half-beat rubs and walking-bass approach notes are style; long ones are not.
- `lead ... dB`: how far the lead stands above everything else in its own bands. Compare it between blocks: a drop shows where
  the lead is being buried.
- `stems`: loudness of each part after mixing. Use it to find what covers the lead.
- `singer`: sung notes that are off pitch. See the vocals reference for false alarms.
- `tune` (newer versions, also with `--check`): the lead in numbers, block by block. Compare the blocks: a chorus that has the
  range, the density and the rhythm of the verse does not stand out. The share of chord tones is a description, not a mark.
- `!! ... begins ... before ... has ended`: two sung notes overlap. The singer finishes the first and comes in late with the second.
- `limiter` (newer versions, below `master`): how far the peaks are pushed down, over the whole song and in every block. A mean of
  1 to 2 dB in the loudest blocks is usual for a loud song. If one block has much more than the others, lower its `Section.loud` or
  tame the part that makes its peaks. If all of them do, lower `LOUDNESS`.

## References

- [references/arrangement-and-mix.md](references/arrangement-and-mix.md): read before choosing patches, voicing chords, or
  setting levels and effects.
- [references/soundfonts.md](references/soundfonts.md): read before choosing between GeneralUser GS and SGM for a part (newer versions).
- [references/vocals.md](references/vocals.md): read before writing any part with lyrics.
- [references/synthesis.md](references/synthesis.md): read before using a synthesized instrument or a patch of Surge XT, or writing an
  instrument (`Part(synth=...)`).
