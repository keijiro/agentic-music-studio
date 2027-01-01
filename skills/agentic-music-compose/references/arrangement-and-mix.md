# Arrangement and mix

Patches are `(bank, program)`, zero-based. Search them with `uv run python -m studio.sf2 <word>`, those of SGM with
`studio.sf2 sgm <word>` (newer versions). [soundfonts.md](soundfonts.md) tells when to use which.
The renderer fails on a bank that does not exist instead of falling back to another sound.

## Harmony

- Always write the bar lines in `mel`: they are checked.
- Cut broken chords and block chords at every chord change. Notes ringing over the change are the most frequent real clash.
- A ninth in the voicing under a melody on the minor third, or a major seventh under a melody on the root, makes an ugly
  minor ninth. Write `m7` instead of `m9` in the chart there, and `6` for a tonic when the tune sits on the root.
- A sung ninth held over a dominant's third rubs as well.
- Give noises (wind, taiko, reversed cymbal) `mix["ignore"] = True`, or they flood the clash report.

## Accompaniment

`studio.patterns` (newer versions) writes parts from `Section(chart=...)`, so a new chart or key changes the whole band. Chords
move as little as possible, contain no semitones or minor ninths, and end where the chord changes.

- `chords(part, bar, ["X--x--x-........", ...])` and `bassline(part, bar, ["R--r..8-R--5..a-", ...])` take a rhythm of sixteenths
  for each bar. `P` and `p` in `chords`, and `n` in `bassline`, bring the next chord in ahead of the bar line.
- `hold` ties common tones, `arp` runs through the voicing, `wall` puts chords under a tune in its rhythm, `tumble` falls down the
  chord tones, `drums` takes one pattern for each bar.
- Give each part its own range with `centre`, `lo` and `hi`. Two parts that share one double each other instead of filling the
  sound. About 62 to 66 suits keys and pads, 74 to 80 bells and plucks.
- The voicings leave the root of sevenths, ninths and sus chords to the bass where they can. Without a bass part they sound like
  other chords.
- The approach notes of a bass line (`a`, `A`) appear in the clash report as notes outside of the chord. They are meant.
- The patterns know the chart, not the tune. Keep them out of the way of the voice: rests where it has short notes, and the ninths
  of the section above still apply.

## Patches

The numbers in this section were measured with GeneralUser GS. Do not apply them to SGM: audition it, and look at its stems.

- **Slow attack**: strings, pads and choirs speak late. `LATENCY` in `score.py` (`LATENCY_SGM` for SGM) plays the known patches early, and
  `studio.audition` shows what is left after that. For a slow patch that is not in the table, set a negative `push` (ms) on
  the part, about 60 % of the measured attack. The attack varies with pitch and velocity: judge the range the part uses.
  Measured without compensation, 0:095 needs 160-340 ms.
- Even compensated, 0:048 and 0:049 are wrong for short off-beat chords. Use 0:041, or pizzicato 0:045.
- **Unclear pitch**: 0:098 Crystal and 0:009 Glockenspiel must not carry a melody alone. Double them.
- **Resonances**, to be notched with a narrow `pk` band: ride of the Jazz kit (128:32) at 501 Hz, snare of the Power kit
  (128:16) at 207 Hz. A constant horizontal line in `overview.png` is the sign of another one.
- **Kick**: the Dance kit (128:26) has almost nothing below 60 Hz. Layer the kick of kit 128:2 under it.
- **Reversed cymbal** (0:119): the swell has to peak on the downbeat. Start the note early by the length of the swell, with
  `human=(0, 0)`, and measure where the peak lands.
- One drum key can be retuned with the GS NRPN through `cc`, in 50-cent steps around 64:
  `cc={99: 24, 98: <key>, 6: 61, 101: 127, 100: 127}` lowers it by 1.5 semitones.

## Levels

- `level` is loudness in LU relative to a lead at 0, measured after the part's EQ and effects. It is not a fader: do not
  compensate for velocity or for a quiet patch.
- It is matched once over the whole section. Changes over time belong in the notes (`vel`, `dyn`, `expr=True`), in
  `part.fade((beat, dB), ...)` (newer versions), which moves the fader after the matching, echoes and reverb included, or in
  `mix["automation"]`, a function `(buffer, reverb amount) -> reverb send` that runs after the matching and may edit the
  buffer in place.
- Sections end up at `Section.loud` LUFS. The dynamics between sections are written there, not in the master.
- Loud masters overshoot when encoded as MP3, by up to 1 dB. Set `CEILING` to about -2 for a loud song.

## Effects

- A part's `fx` are functions on its stem: 48 kHz stereo, starting `render.PRE` seconds before the first beat.
  Convert beats with `section.time(beat) + PRE`.
- `mix.throw` echoes chosen notes only. `mix.shimmer` is a reverb an octave up, for glassy sustained parts.
- Parts whose name starts with `kick` push the others aside. `pump=(depth, beats)` closes a part smoothly and lets it swell back
  over that many beats (newer versions): about `(0.8, 0.5)` for a sub bass, `(0.5, 0.5)` for a bass, `(0.5, 0.8)` for held chords,
  `(0.3, 0.4)` for short ones. Ghost strokes of the kick do not count. `Section(pulse=[beats])` keeps the pump going where no
  kick plays. `duck` is the older, harder version, with a fixed return.
- `hole=0.3` takes 3 dB out of the middle of a part, 600 to 3800 Hz in the centre, while a part with `mix["lead"]` plays (newer
  versions). Give it to chords and pads that cover the voice, before you lower them: their width and their level between the
  phrases stay.
- `section.stop(a, z, keep=("vocal", "riser"))` (newer versions) silences everybody else between two beats, which makes the hit
  after it larger. Notes inside of the stop disappear from the MIDI file too. Nothing that rang before a stop comes back after it,
  so list in `keep` what should ring through, such as a cymbal. The reverb rings on: half a second into the stop, a hall with
  `rev=0.2` has lost 30 dB and a plate 37.
- Give the kick and the bass next to no reverb, and high-pass everything that does not need its low end.
- Some samples ring for seconds with every effect off (the concert bass drum, 8:116). Shorten them with a window in `fx`.
