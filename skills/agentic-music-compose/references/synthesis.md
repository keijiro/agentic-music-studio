# Instruments of your own

GeneralUser GS is a General MIDI set. Supersaws, 808s, deep kicks, filter sweeps, sampled voices and noises that belong to the
story of a song are better synthesized. Write them in the song, as functions, and give them to a part as its `synth`.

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
- `LATENCY` applies only to parts that use their stem. Set `push` if a synthesized attack is slow.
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
