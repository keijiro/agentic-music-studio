# Vocals

## Words

- `Part.mel(..., lyric="かな")` takes one mora per note, and the count is checked. Long marks and the small っ count as one;
  a small ゃゅょ belongs to the kana before it.
- Spell as sung: the particles は and へ are わ and え, and a long o is おお (もお, not もう).
- Leave gaps where the singer breathes. A gap longer than `voicevox.BREATH` starts a new phrase, and phrases are the unit
  that is sung and cached.

## Setting up the part

- Lead: patch `(1, 81)` (with `font="gugs"` in a section that uses SGM, which lacks it), `expr=True`, some `glide`, then `mix["lead"] = True` and `mix["vocal"] = True`.
  `vocal` parts, harmonies included, are left out of the off-vocal version (`OFFVOCAL = True` in `song.py`).
- `mix["singer"] = "四国めたん"` (a name in `voicevox.SINGERS`) hands the part to VOICEVOX. A part with lyrics but no
  singer is sung by the formant voice in `voice.py`, which is only a guide.
- Newer versions know 四国めたん (also あまあま, ヒソヒソ and セクシー, as in `四国めたん（ヒソヒソ）`), 春日部つむぎ, 雨晴はう, 波音リツ,
  冥鳴ひまり, 九州そら (also あまあま) and WhiteCUL. Their terms allow songs, also commercial ones, with the credit below. For anybody else
  in `s0.vvm`, read `voicevox/models/TERMS.txt` first, and add the style as the comment at `SINGERS` says.
- **The credit is required.** Set `VOCAL = "VOICEVOX:<singer>"` in `song.py`, and tell the user that it must accompany the
  song wherever it is published. The build adds every singer that you left out to the comment tag and prints the tags of both
  versions: an off-vocal version with voice samples in it needs a credit too. An effect in `fx` that
  takes sung audio from a cache of its own hides the singer. Then the names noted by an earlier build, in
  `build/<song>/*.voices.json`, are used: after deleting those files, clear that cache as well. A `synth` has no such problem.

## Ornaments

- The suffixes of `mel` are sung: `<` scoops into the note, `>` lets its end fall, `!` and `^` are louder, `?` is softer,
  `'` and `^` are short. The bends are applied after `mix["tune"]`, so a tune does not have to know about them.

## Effects for a voice

Newer versions have four of them in `studio.mix`. They go first into the `fx` of a part, because they are made for the level at
which VOICEVOX sings: `fx=[mix.tame, lambda x: mix.sparkle(x, 0.14), lambda x: mix.double(x, 0.3)]`.

- `tame` holds back harshness between 2.2 and 4.5 kHz and the esses, only while they dominate. Gentle voices hardly change.
- `sparkle(x, 0.14)` adds overtones above 12 kHz, where VOICEVOX ends. They come out about 20 dB below the octave under them.
- `double(x, 0.3)` puts a wide double behind the voice, made of the same take. `spread(x)` is the double alone, for a treatment
  of its own. A part that sings the line once more sounds larger, but costs another take.

## Limits of VOICEVOX

- The teacher style that supplies the phrasing breaks above G5, counted after the singer's key adjustment, and the note turns
  to noise. `voicevox.CEILING` lowers the adjustment for such phrases. Prefer a key that keeps the tune below it.
- Use `s0.vvm` from VVM 0.17.1. The one in 0.18.0 has no teacher (style 6000), and its `s1.vvm` does not run on core 0.17.2.
- `singer` lines in the report list notes more than a semitone off or without a clear pitch. Newer versions measure the voice
  before the effects of its part, so doubling or a pitch effect does not count as an error. A ひ after a rest can be reported
  an octave low (about -1194 cents) although it is in tune.

## Takes

- The teacher's prediction varies between runs. `build/voice/` therefore holds the takes: deleting it changes the performance.
  Never clear it without asking, and keep it if the user likes the current take.
- Changing notes, words, timing, dynamics or ornaments of a phrase makes a new take of that phrase. Changing only the mix does
  not.

## Tuning

- Start with `mix["tune"] = studio.tuning.delivery()`, if the installed version has it. It gives short vowels and the
  first sound of a phrase the time that they need and keeps the voice in tune. Its arguments are the manner of the singer, so choose them for
  the song: `keep`, `vib`, `rate`, `scoop`, `leap`, `snap`, `slide`, `even`, `hold`, `level` are explained in the docstring.
- `mix["mouth"] = 2` makes the singer younger: a mouth that is two semitones smaller, at the same pitch and time. It soon gets
  thin, so try 1 or 2, and compare with 0 before you keep it. Below 0 the voice is more grown-up. Vibrato and scoops become
  faster or slower along with it. The name in the credit stays the same.
- Adding or changing a tune or a mouth makes new takes of all phrases of the part. Settle it before the user picks a take to keep.
- A function of the start of a phrase (seconds in the stem, `render.PRE` included) that returns such a pair sings each phrase in a
  manner of its own.
- For more than that, `mix["tune"] = (version, edit)` edits phoneme lengths, pitch and volume of the query before synthesis. The
  version string is part of the cache key: raise it whenever the logic changes, or the old take is reused.
- `mix["singer"]` can also be a function `(start, render)` that mixes several styles of the same phrase, such as normal and
  whispered. The styles are separate names in `SINGERS`.
- Another repair that helped: ease back strong open vowels on the downbeats.
- Give each harmony its own vibrato speed (`rate`), narrower than the lead's, so that the voices do not pulse together.
