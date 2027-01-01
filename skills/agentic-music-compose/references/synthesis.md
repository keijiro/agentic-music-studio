# Synthesized instruments

The SoundFonts are General MIDI sets. Supersaws, 808s, deep kicks, filter sweeps, sampled voices and noises that belong to the
story of a song are better synthesized. A part that has a `synth` is played by a Python function.

| Source | Good for |
| --- | --- |
| SoundFont (no `synth`) | acoustic and General MIDI sounds: pianos, strings, winds, guitars, drum kits |
| `studio/instruments.py` | the standard roles of electronic music: kicks, 808s, supersaws, risers, sung chops. Few arguments, made for a mix |
| `studio/surge.py` | synthetic sounds with a character: pads that move, plucks, electric keys, acid and distorted basses, leads |
| a function in the song | what belongs to this song alone |

Older versions of the engine lack `instruments.py` or `surge.py`.

## Ready-made instruments

```python
from studio.instruments import kick, rubber, saws

s.part("bass", (0, 81), synth=partial(rubber, decay=0.2, peak=1800), level=-9, rev=0, eq=[("hp", 80)])
```

| | |
| --- | --- |
| Chords | `saws` supersaws with a filter and a compressor, `pad` soft and slow |
| Small and pitched | `glass` music box, `chip` pulse wave of a console, `pluck` from a muted synth to a harpsichord |
| Voices | `sampler` plays a VOICEVOX singer, cut into morae: chops, scat, choirs |
| Bass | `sub` 808, `rubber` saws behind an elastic filter, to be played above a `sub` or alone |
| Drums | `kick`, `snare`, `clap`, `snap`, `hats` |
| Transitions | `riser` up or `down`, `impact` |

- The docstrings explain the arguments. Change them: defaults that are left alone make every song sound like the one before.
- Every drum needs a part of its own with `drum=True`. The key is ignored, except that A#2 opens the `hats`. `snare` and `hats` mix
  in the drum kit of the patch, by `sample`.
- `sub` and `rubber` play one note at a time. They slide into the next note with `~` or `legato=True`.
- A note of `riser` is the whole sweep: let it end where the next part of the song starts. `impact` rings for about two seconds.
- Keep the lowest octave for one part at a time. `rubber` reaches an octave below its notes: high-pass it at about 80 Hz when a
  `sub` plays too, and never lower than 30 Hz. Leave both without reverb.
- `hats` are as loud at 20 kHz as at 8 kHz. Darken them with `eq` if the report shows too much `air`.
- `sampler` takes `words` in kana, one mora for every beat that is struck, around and around: `words="ぱぱぱら"`. A chord sings the
  same mora, っ is a rest. A choir is `words="う", snap=0, tail=0.25, push=2, wall=0.5` on held chords. Each mora is sung once for
  every pitch, so the first build takes longer, and the takes stay in `build/voice/`.
- **The singer of a `sampler` needs a credit**, in the off-vocal version too. The build adds it to the tags; tell the user.
- `wob` lets `saws`, `pad` and `rubber` breathe: `[(from beat, to beat, pulses per beat, depth), ...]`.

## Patches of Surge XT

```python
from studio.surge import surge

s.part("keys", (0, 4), synth=surge("Keys/EP 2", fx="no sends"), level=-12, rev=0.2)
s.part("bass", (0, 38), synth=surge("Basses/Squared", octave=1, fx="inserts", move={"a.filter1.cutoff": [(0, -30), (16, 0)]}),
       level=-9, rev=0)
```

Surge XT is installed apart from the engine. If `studio.surge.available()` is false, the README's "セットアップ" has the step: it
compiles for some minutes and takes about 600 MB, so ask the user first. Without it, `--check` works but a build stops.

There are 3500 patches, and a name does not tell how one behaves. Search by what was measured, and then read the names:

```sh
uv run python -m studio.surge                               # explains the columns
uv run python -m studio.surge basses/ pitch=-12 attack=..10 tail=..0.3 width=..5 sort=bright
uv run python -m studio.surge pads/ voices=poly pitch=0 plays=no bright=600..1500 width=20..
uv run python -m studio.surge "Keys/EP 2" filter            # one patch: its numbers, and its parameters with their ranges
```

- **Octave**: nine of ten basses and almost half of the leads sound one or two octaves below the written note. `pitch=-12` needs `octave=1`,
  unless the part is written an octave higher already.
- **Chords**: three quarters of the basses and leads are `mono`. Of a chord they play one note, without a warning.
- **Dynamics**: more than half of the basses and leads ignore the velocity (`touch` near 0), so accents do nothing. Use `expr=True`, or
  move the filter.
- **Slow attack**: most pads and half of the strings need a negative `push`, about 60 % of `attack`. `studio.audition` leaves out parts
  with a `synth`; the numbers of `studio.surge` replace it.
- **Effects**: most patches bring a delay or a reverb, and `tail` was measured with them. Start with `fx="no sends"` and give the part
  the `rev` of the song, or it stands in a room of its own. Some have a delay or a reverb among the inserts as well: list `fx.` to
  see. `fx="none"` takes away the distortion and the EQ too, which may be what made the sound.
- **Movement**: `plays` marks patches that play a melody or a rhythm by themselves. Keep those for a place that is built around them.
- Values in `set` and `move` are absolute, so look up the present one first. A cutoff counts semitones from 440 Hz (-24 is 110 Hz, 36
  is 3.5 kHz), and the filter envelope comes on top. Times are powers of two: -3 is an eighth of a second, 1 is two seconds.
- One patch in six has two scenes that sound together. Change `b.` along with `a.` there; `scenemode` in the list is not 0 then.
- Avoid patches that `may differ in every build`: the song changes when its cache is lost.
- The numbers are those of a C4, and no number tells whether a sound is right for the song. Give the user two or three candidates
  for an important part, and say which octave and register you assumed.

## Instruments of your own

Write them as functions in the song, and give them to a part as its `synth`.

```python
# songs/my_song/instruments.py
import numpy as np
from studio.render import SR
from studio.synth import TAU, line, moving, notes, saturate, stereo, unison


def pad(part, n, *, attack=0.25, cutoff=1500):
    def tone(f, t, d, v, rng):
        return unison(np.full(len(t), f), rng, 5, 0.13) * (np.minimum(1, t / attack) * v)[:, None]
    return moving(notes(part, n, tone, release=0.4), np.full(n, float(cutoff)))


def sub(part, n):
    f, amp, age, vel = line(part, n, slide=True)
    return stereo(np.sin(TAU * np.cumsum(f) / SR) * np.exp(-age) * vel * amp)


def dirty(part, n, *, stem, push=6):        # an argument called stem receives what the SoundFont plays
    return saturate(stem, push)
```

```python
# songs/my_song/track.py
s.part("pad", (0, 89), synth=partial(pad, cutoff=900), level=-12, rev=0.3, eq=[("hp", 200)])
```

## The contract

- An instrument takes the part and the number of samples `n`, and returns `n` stereo samples at 48 kHz that start
  `render.PRE` seconds before the first beat. `synth.spot(seconds)` gives the index of a moment.
- It plays `part.played`: `(start, end, key, velocity, note)` in seconds, with swing and humanisation already applied. The
  note holds the suffixes (`note.tag`) and its place in beats (`note.t`).
- EQ, compression, effects, width, level and reverb of the part follow after it, as for any other part. The level is matched by
  loudness, so the gain of the instrument does not matter.
- The patch is only written into the MIDI file. Choose one that resembles the instrument. With a `stem` argument it is heard.
- The latency tables of `score.py` apply only to parts that use their stem. Set `push` if a synthesized attack is slow.
- `synth` and `mix["singer"]` exclude each other.

## The building blocks

They are in `studio/synth.py`; read the docstrings there. `notes` adds up polyphonic notes and `line` describes a monophonic
part sample by sample. `saw`, `pulse` and `unison` are band-limited. `moving` is a filter with a cutoff for every sample,
`along` turns `[(beat, value), ...]` into such a curve, and `sway` makes held chords pulse. `saturate`, `squash` and `layer` work
at any input level, and are useful in `fx` and on the section bus too.

## The cache

- What an instrument played is kept in `build/synth/`. It plays again when its notes, the tempo, the chart, its arguments, its
  own code, or any function or table of the song that it refers to has changed. There is nothing to bump or to clear.
- So it may depend on its own part and section only. If it reads another part, `part.mix` or a file, the cache cannot know.
- Seed every random generator inside of the instrument, or two builds of the same score differ.
- `!! ... refers to an object` in the build output names a part that is never cached. Use plain values, tuples, dicts, arrays
  and functions as arguments and globals, not instances of classes.
- An instrument may call `voicevox.sing`, to play with sung syllables. The singer is remembered for the credits. Do not wrap
  that call in an `lru_cache`: the sung phrases are cached already, and the second part that uses one would lose its credit.

## Judging it without hearing it

- Compare `stems` and `balance` in the report with a part that is known to work, and look for constant horizontal lines in
  `overview.png`.
- Keep energy above 15 kHz and below 30 Hz out of the instrument. Limit harmonics that you add up yourself to `f * h < 15000`.
- Let amplitudes start and end at zero over a millisecond or more: a step is a click.
- Defaults that served one song make the next one sound the same. Choose the character for the song at hand.
