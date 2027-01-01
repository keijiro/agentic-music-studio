# GeneralUser GS or SGM

Newer versions of the engine play two SoundFonts: GeneralUser GS 2.0.3 (`"gugs"`, the default) and SGM V2.01 (`"sgm"`, installed
separately, see the README). `Section(font="sgm")` changes the default of a section, and `part(..., font=...)` that of one part.

```python
s = Section("verse", bars=8, tempo=96, chart=CHART, font="sgm")
s.part("piano", (0, 0))
s.part("ukulele", (8, 24), font="gugs")
```

## Choosing

- **Preference**: the user generally prefers the sound of SGM. Start new songs with `font="sgm"`, and use GUGS where there is a reason.
  Do not change the SoundFont of an existing song unasked: that changes its sound, timing and balance.
- **Only in SGM**: House `(128, 13)`, CR-78 `(128, 27)`, TR-707 `(128, 29)`, TR-909 `(128, 30)`.
- **Only in GUGS**: Ukulele `(8, 24)`, Chorused Clean Gt. `(8, 27)`, Doctor Solo `(8, 81)`, Wah Guitar `(11, 29)` (CC21), Velo Strings
  `(11, 49)`, and the saw `(1, 81)` of the sung lead.
- Both have the 128 programs of bank 0. In other banks the same numbers can be another sound or none; the renderer fails if there is none.
  Look them up: `uv run python -m studio.sf2 sgm <word>`.
- **Dynamics**: at note 60, GUGS adds an attack sample above velocity 56 for the violin and 69 for the cello. SGM plays one
  sample at every velocity there, so its bowing does not get harder with the dynamics. `expr=True` lifts soft notes to
  `50 + 0.55 v`, which can put them above those thresholds.
- **Width**: see S/M below. SGM strings, brass, pads and electric pianos have about as much side as mid, and lose more in mono. Narrow them
  with `width` if they have to stay out of the way. Many others are mono in SGM and stereo in GUGS, or the other way round.
- **Brightness**: see the last column. The nylon, steel and clean guitars and the fingered bass of SGM are much darker, its electric piano 1, vibraphone, synth strings
  and warm pad much brighter. Set `eq` anew after a change of the SoundFont.

## Four-bar phrase measurements

SpessaSynth Core 4.4.16, GS mode, 48 kHz, no reverb or chorus, the same MIDI for both. Values depend on register, voicing and dynamics.

- **S/M**: side power relative to mid in dB. M means identical channels.
- **Δ high**: SGM minus GUGS in dB, for the share of the power at or above 4 kHz.

| Patch | SGM preset | GUGS preset | S/M SGM | S/M GUGS | Δ high |
|---|---|---|---:|---:|---:|
| (0, 0) | Piano 1 | Grand Piano | -7.5 | -14.6 | -2.7 |
| (0, 1) | Piano 2 | Bright Grand Piano | -7.4 | -14.6 | -5.3 |
| (0, 4) | E.Piano 1 | Tine Electric Piano | -2.9 | M | +19.1 |
| (0, 5) | E.Piano2 | FM Electric Piano | -0.9 | -17.1 | -1.2 |
| (0, 11) | Vibraphone | Vibraphone | -7.3 | M | +10.3 |
| (0, 16) | Organ 1 | Tonewheel Organ | 0.3 | M | -2.1 |
| (0, 24) | Nylon-str. Guitar | Nylon Guitar | M | M | -12.1 |
| (0, 25) | Steel-str.Gt | Steel Guitar | M | M | -17.4 |
| (0, 27) | Clean Guitar | Clean Guitar | M | M | -19.0 |
| (0, 29) | Overdrive Guitar | Overdrive Guitar | M | M | +1.4 |
| (0, 30) | Distortion Guitar | Distortion Guitar | M | M | -6.1 |
| (0, 32) | Acoustic Bass | Acoustic Bass | M | M | -6.6 |
| (0, 33) | Fingered Bass | Finger Bass | M | M | -18.2 |
| (0, 36) | Slap Bass 1 | Slap Bass 1 | M | M | -8.4 |
| (0, 38) | Synth Bass 1 | Synth Bass 1 | M | -15.4 | -9.8 |
| (0, 40) | Violin | Violin | M | M | -4.2 |
| (0, 42) | Cello | Cello | M | M | -0.1 |
| (0, 46) | Harp | Orchestral Harp | M | -19.4 | +4.4 |
| (0, 48) | Strings | Fast Strings | -0.1 | -10.8 | +1.3 |
| (0, 49) | Slow Strings | Slow Strings | 0.0 | -10.8 | +1.5 |
| (0, 50) | Synth Strings 1 | Synth Strings 1 | -1.7 | M | +11.3 |
| (0, 56) | Trumpet | Trumpet | M | M | +0.3 |
| (0, 61) | Brass 1 | Brass Section | 0.0 | -11.5 | +3.3 |
| (0, 65) | Alto Sax | Alto Sax | M | M | +4.7 |
| (0, 71) | Clarinet | Clarinet | M | M | -6.2 |
| (0, 73) | Flute | Flute | M | M | +6.7 |
| (0, 80) | Square Wave | Square Lead | M | M | +0.7 |
| (0, 81) | Saw Wave | Saw Lead | M | -16.4 | +3.4 |
| (0, 86) | 5th Saw Wave | 5th Saw Wave | M | -9.7 | +0.4 |
| (0, 89) | Warm Pad | Warm Pad | -0.7 | -15.8 | +7.3 |
| (128, 0) | STANDARD 1 | Standard 1 | -9.2 | -17.3 | +3.4 |
| (128, 25) | TR-808 | 808/909 | -15.7 | -18.8 | -1.3 |

GUGS Fast Strings Mono `(1, 48)` and Slow Strings Mono `(1, 49)` still pan samples by pitch: -16.2 and -16.5 dB S/M. `width=0` makes a
part mono.

## Attack

Each SoundFont has its own table of the milliseconds by which slow patches are played early: `LATENCY` for GUGS and `LATENCY_SGM` in
`score.py`. `studio.audition` shows what is left. The attack of SGM does not change with velocity in most patches, but it does with
pitch: the strings `(0, 48)` need 59 ms at C3 and 166 ms at C5, and the table holds one value for all keys.

Slow SGM pads and effects that are not in the table, median of C3, C4 and C5: Bowed Glass `(0, 92)` 83 ms, Metal Pad `(0, 93)` 235 ms,
Sweep Pad `(0, 95)` 220 ms, Soundtrack `(0, 97)` 93 ms, Goblin `(0, 101)` 369 ms. Set `push` on the part.
