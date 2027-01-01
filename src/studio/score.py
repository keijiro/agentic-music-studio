"""Score layer: a compact text notation -> notes -> performed MIDI events.

Notation for Part.mel():
    C5:1.5      pitch and length in beats (length is sticky)      Bb4+D5+F5:2  chord
    r:1         rest                                              _:2          extend previous note
    |           bar line: raises an error if the bar does not add up
    suffixes    ! accent   ' staccato   ^ marcato   ~ legato   ? ghost   < scoop in   > fall off   = unswung
"""
from __future__ import annotations

import inspect
import random
import re
from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np

from .paths import FONTS

STEP = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
PITCH = r"[A-G](?:##|bb|#|b)?-?\d"
TOKEN = re.compile(rf"^(r|_|{PITCH}(?:\+{PITCH})*)(?::([\d./]+))?([!'^~?<>=]*)$")
# Milliseconds by which slow-speaking patches are played early, so that they are heard on the beat
# (about 60 % of the attack time that studio.audition measures). Every SoundFont needs its own table.
LATENCY = {(0, 40): 70, (0, 41): 28, (0, 42): 80, (0, 43): 65, (0, 45): 32, (0, 48): 52, (0, 49): 110, (0, 50): 130, (0, 52): 85,
           (0, 57): 12, (0, 58): 42, (0, 60): 24, (0, 66): 14, (0, 72): 35, (0, 73): 20, (0, 89): 100, (11, 100): 22}
LATENCY_SGM = {(0, 19): 41, (0, 20): 20, (0, 22): 22, (0, 23): 19, (0, 40): 26, (0, 41): 34, (0, 42): 17, (0, 43): 28, (0, 44): 100,
               (0, 45): 16, (0, 48): 63, (0, 49): 104, (0, 50): 71, (0, 51): 18, (0, 52): 57, (0, 53): 15, (0, 54): 19, (0, 57): 18,
               (0, 58): 49, (0, 60): 29, (0, 61): 26, (0, 62): 13, (0, 63): 13, (0, 64): 39, (0, 65): 16, (0, 66): 27, (0, 67): 24,
               (0, 70): 21, (0, 71): 13, (0, 72): 14, (0, 73): 18, (0, 74): 38, (0, 75): 33, (0, 76): 25, (0, 77): 23, (0, 78): 22,
               (0, 89): 175, (0, 110): 27}
LATENCIES = {"gugs": LATENCY, "sgm": LATENCY_SGM}
NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def pitch(s: str) -> int:
    m = re.fullmatch(r"([A-G])(##|bb|#|b)?(-?\d)", s)
    if not m:
        raise ValueError(f"bad pitch {s!r}")
    acc = {None: 0, "#": 1, "b": -1, "##": 2, "bb": -2}[m[2]]
    return 12 * (int(m[3]) + 1) + STEP[m[1]] + acc


def morae(text: str) -> list[str]:
    """Split kana into singable units: small ya/yu/yo join the kana before them; long marks and the small tsu count."""
    return re.findall(r"[ぁ-んァ-ヶー][ゃゅょャュョぁぃぅぇぉァィゥェォ]?", re.sub(r"\s", "", text))


def stress(tag: str) -> int:
    """What the accent and ghost suffixes add to the velocity of a note."""
    return 14 * ("!" in tag) + 18 * ("^" in tag) - 30 * ("?" in tag)


def name(p: int) -> str:
    return f"{NAMES[p % 12]}{p // 12 - 1}"


@dataclass
class Note:
    t: float          # beats from section start
    d: float          # beats
    p: int
    v: float
    tag: str = ""     # articulation suffixes
    lyric: str = ""   # one mora


class Part:
    """One instrument inside one section. Rendered as its own stem."""

    def __init__(self, section, name, patch, *, drum=False, level=-6.0, pan=0.0, rev=0.2, gate=0.94,
                 legato=False, expr=False, vib=0, human=(5, 4), push=0.0, strum=0.0, swing=True, accent=5,
                 bendrange=12, eq=(), comp=None, drive=0.0, chorus=0.0, delay=None, width=1.0, duck=0.0, fx=(), cc=None,
                 glide=0.0, synth=None, pump=None, hole=0.0, font=None):
        self.font = font or section.font        # the SoundFont of the patch: "gugs" (GeneralUser GS) or "sgm" (SGM V2.01)
        if self.font not in FONTS:
            raise ValueError(f"{section.name}/{name}: there is no SoundFont {self.font!r}, only {', '.join(FONTS)}")
        self.glide = glide      # ms of portamento between connected notes
        self.synth = synth      # an instrument that plays this part instead of the SoundFont, see synth.py
        self.section, self.name, self.patch, self.drum = section, name, patch, drum
        self.gate, self.legato, self.expr, self.vib = gate, legato, expr, vib
        self.human, self.push, self.strum, self.swing, self.accent = human, push, strum, swing, accent
        self.bendrange = bendrange
        self.mix = dict(level=level, pan=pan, rev=rev, eq=list(eq), comp=comp, drive=drive, chorus=chorus,
                        delay=delay, width=width, duck=duck, fx=list(fx), pump=pump, hole=hole)
        self.static_cc = cc or {}
        self.notes: list[Note] = []
        self.ccs: list[tuple[float, int, int]] = []
        self.dyns: list[tuple[float, float, list[float]]] = []
        self.pedals: list[float] = []
        self.fades: list[tuple] = []    # curves of the fader in dB, which add up
        self.voices: list[str] = []     # the VOICEVOX singers in this part, filled in by the mixer
        self.sung = None                # what it sang, before its effects and in mono: also by the mixer

    @property
    def sampled(self):
        """Whether the SoundFont is heard in this part: always, unless it has a synth that takes no stem"""
        return not self.synth or "stem" in inspect.signature(self.synth).parameters

    # ---- writing -------------------------------------------------------------------------------------------
    def at(self, bar, beat=0.0):
        return (bar - 1) * self.section.meter + beat

    def add(self, t, d, p, v=80, tag=""):
        self.notes.append(Note(float(t), float(d), int(p), float(v), tag))
        return self

    def mel(self, bar, text, vel=80, beat=0.0, tr=0, dyn=None, lyric=None):
        """Write a line starting at a bar. dyn=(a, b, ...) spreads a dynamic curve evenly over the phrase.
        lyric is kana, one mora per note; a count that does not match is an error."""
        t0 = t = self.at(bar, beat)
        d, last, new = 1.0, [], []
        for tok in text.replace("|", " | ").split():
            if tok == "|":
                r = (t + 1e-6) % self.section.meter
                if r > 1e-4:
                    raise ValueError(f"{self.section.name}/{self.name}: bar line off by {r:.3f} beats "
                                     f"at beat {t:.3f} (bar {t / self.section.meter + 1:.2f}) in {text[:60]!r}")
                continue
            m = TOKEN.match(tok)
            if not m:
                raise ValueError(f"{self.section.name}/{self.name}: bad token {tok!r}")
            if m[2]:
                d = float(Fraction(m[2])) if "/" in m[2] else float(m[2])
            if m[1] == "_":
                for n in last:
                    n.d += d
            elif m[1] != "r":
                last = [Note(t, d, pitch(x) + tr, vel, m[3]) for x in m[1].split("+")]
                new += last
            t += d
        if dyn is not None:
            dyn = [float(x) for x in dyn]
            xs = np.linspace(t0, t, len(dyn))
            for n in new:
                n.v = float(np.interp(n.t, xs, dyn))
            self.dyns.append((t0, t, dyn))
        if lyric is not None:
            ms = morae(lyric)
            if len(ms) != len(new):
                raise ValueError(f"{self.section.name}/{self.name}: {len(new)} notes but {len(ms)} morae in {lyric!r}")
            for n, m in zip(new, ms):
                n.lyric = m
        self.notes += new
        self._end = t
        return self

    def grid(self, bar, pattern, p, vel=96, step=0.25, times=1, beat=0.0):
        """Step sequencer. X accent, x normal, o soft, g ghost, . rest. Spaces and | are ignored."""
        pat = pattern.replace(" ", "").replace("|", "")
        w = dict(X=1.2, x=1.0, o=0.78, g=0.42)
        p = pitch(p) if isinstance(p, str) else p
        for k in range(times):
            for i, c in enumerate(pat):
                if c in w:
                    self.add(self.at(bar, beat) + (k * len(pat) + i) * step, step, p, min(127, vel * w[c]))
        return self

    def roll(self, bar, beat, dur, p, v0, v1, step=1 / 6):
        """Drum, timpani or tremolo roll with a crescendo."""
        t0 = self.at(bar, beat)
        for i in range(int(round(dur / step))):
            self.add(t0 + i * step, step, pitch(p) if isinstance(p, str) else p, v0 + (v1 - v0) * i * step / dur)
        return self

    def curve(self, num, pts):
        """Controller automation: pts = [(beat, value), ...] in section beats, linearly interpolated."""
        xs, ys = zip(*pts)
        prev = None
        for b in np.arange(xs[0], xs[-1] + 1e-6, 1 / 12):
            v = int(round(float(np.interp(b, xs, ys))))
            if v != prev:
                self.ccs.append((float(b), num, v))
                prev = v
        return self

    def pedal(self, *beats):
        """Legato pedalling: re-pedal at each of these beats; the last one lifts the pedal."""
        self.pedals += [float(b) for b in beats]
        return self

    # ---- performance ---------------------------------------------------------------------------------------
    def fade(self, *points):
        """Move the fader: points = (beat, dB), ... in section beats, linear in between and held outside. `level` is the loudness
        at 0 dB. Echoes and the reverb follow."""
        if not points or any(b <= a for (a, _), (b, _) in zip(points, points[1:])):
            raise ValueError(f"{self.section.name}/{self.name}: the beats of a fade have to rise: {points}")
        self.fades.append(points)
        return self

    def heard(self):
        """The notes that the stops of the section leave. Those inside of a stop are gone, and those that end in one are cut."""
        out = self.notes
        for a, z, keep in self.section.stops:
            if self.name not in keep:
                out = [replace(n, d=a - n.t) if n.t < a - 1e-6 and a < n.t + n.d <= z + 1e-6 else n
                       for n in out if n.t < a - 1e-6 or n.t + n.d > z + 1e-6]
        return out

    def events(self):
        """-> [(seconds, order, kind, a, b)] with humanisation, swing, expression, vibrato and bends applied."""
        sec, rng = self.section, random.Random(f"{self.section.name}/{self.name}")
        push = self.push - (LATENCIES[self.font].get(tuple(self.patch), 0) if self.sampled and not self.drum else 0)
        ev, played = [], []
        straight = lambda b: b
        notes = sorted(self.heard(), key=lambda n: (n.t, n.p))
        jit_t, groups = {}, {}
        for n in notes:
            groups.setdefault(round(n.t, 4), []).append(n)
        for n in notes:
            k = round(n.t, 4)
            if k not in jit_t:
                jit_t[k] = max(-2.2, min(2.2, rng.gauss(0, 1))) * self.human[0] / 1000
            warp = sec.warp if self.swing and "=" not in n.tag else straight
            gate = 0.45 if "'" in n.tag else 0.6 if "^" in n.tag else self.gate
            t0 = sec.time(warp(n.t)) + jit_t[k] + push / 1000 + groups[k].index(n) * self.strum / 1000
            t1 = sec.time(warp(n.t + n.d * gate)) + jit_t[k] + push / 1000
            if (self.legato or "~" in n.tag) and not ("'" in n.tag or "^" in n.tag):
                t1 = sec.time(warp(n.t + n.d)) + jit_t[k] + push / 1000 + 0.035
            v = n.v + rng.gauss(0, 1) * self.human[1]
            pos = n.t % sec.meter
            if abs(pos) < 1e-3:
                v += self.accent
            elif abs(pos - round(pos)) > 1e-3:
                v -= self.accent * 0.6
            v += stress(n.tag)
            if self.expr:
                v = 50 + v * 0.55
            played.append([t0, max(t1, t0 + 0.03), n.p, int(max(1, min(127, round(v)))), n])
        # a re-struck key must be released first
        by_pitch = {}
        for x in played:
            by_pitch.setdefault(x[2], []).append(x)
        for xs in by_pitch.values():
            xs.sort(key=lambda x: x[0])
            for a, b in zip(xs, xs[1:]):
                a[1] = max(a[0] + 0.015, min(a[1], b[0] - 0.006))
        unit = 8192 / self.bendrange
        self.played = sorted(played, key=lambda x: x[0])
        if self.glide:
            for a, b in zip(self.played, self.played[1:]):
                if b[0] - a[1] < 0.07 and a[2] != b[2] and "<" not in b[4].tag:
                    d, k = max(-7, min(7, a[2] - b[2])), self.glide / 1000
                    ev += [(b[0] - 0.002 + k * i / 8, 2, "bend", int(d * unit * 0.8 * (1 - i / 8) ** 1.6), 0) for i in range(9)]
        for t0, t1, p, v, n in played:
            ev += [(t0, 3, "on", p, v), (t1, 1, "off", p, 0)]
            if "<" in n.tag:
                k = min(0.11, (t1 - t0) * 0.4)
                ev.append((t0 - 0.002, 2, "bend", int(-1.3 * unit), 0))
                ev += [(t0 + k * i / 8, 2, "bend", int(-1.3 * unit * (1 - i / 8) ** 1.5), 0) for i in range(1, 9)]
            if ">" in n.tag:
                a = t0 + (t1 - t0) * 0.55
                ev += [(a + (t1 - a) * i / 12, 2, "bend", int(-4 * unit * (i / 12) ** 1.6), 0) for i in range(1, 13)]
                ev.append((t1 + 0.05, 2, "bend", 0, 0))
            if self.vib and t1 - t0 > 0.42:
                a, b = t0 + min(0.32, (t1 - t0) * 0.4), t1 - 0.03
                ev.append((t0, 0, "cc", 1, 0))
                ev += [(a + (b - a) * i / 8, 0, "cc", 1, int(self.vib * min(1, i / 4))) for i in range(9)]
                ev.append((t1, 0, "cc", 1, 0))
        if self.expr:
            ev += self._expression(played)
        for b, num, val in self.ccs:
            ev.append((sec.time(b), 0, "cc", num, max(0, min(127, val))))
        for i, b in enumerate(self.pedals):
            ev.append((sec.time(b) + 0.004, 0, "cc", 64, 0))
            if i < len(self.pedals) - 1:
                ev.append((sec.time(b) + 0.07, 4, "cc", 64, 127))
        return sorted(ev, key=lambda e: (e[0], e[1]))

    def _expression(self, played):
        """Continuous CC11: the written dynamic curve times a gentle swell on every long note."""
        out, prev = [], None
        spans = sorted((x[0], x[1]) for x in played)
        if not spans:
            return out
        end = spans[-1][1]
        starts = np.array([s for s, _ in spans])
        for t in np.arange(0, end + 0.05, 0.03):
            b = self.section.beat(t)
            v = 92.0
            for a, z, d in self.dyns:
                if a - 0.02 <= b <= z + 0.3:
                    v = float(np.interp(b, np.linspace(a, z, len(d)), d))
            i = int(np.searchsorted(starts, t, side="right")) - 1
            if i >= 0:
                s, e = spans[i]
                if e - s > 0.7 and s <= t <= e:
                    x = (t - s) / (e - s)
                    v *= 0.86 + 0.14 * np.sin(np.pi * min(1.0, 0.15 + x * 0.95)) ** 0.8
            c = int(max(8, min(127, 38 + v * 0.82)))
            if c != prev:
                out.append((float(t), 0, "cc", 11, c))
                prev = c
        return out


class Section:
    """A stretch of music with one meter. tempo = number or [(beat, bpm), ...] (linear between points)."""

    def __init__(self, name, *, title="", meter=4.0, bars=8, tempo=120, swing=0.5, space="hall", loud=-16.0,
                 chart=None, bus=(), gap=0.0, wet=1.0, swing_unit=1.0, marks=None, pulse=(), font="gugs"):
        self.name, self.title, self.meter, self.bars = name, title or name, float(meter), bars
        self.swing, self.space, self.loud, self.gap, self.wet = swing, space, loud, gap, wet
        self.bus = list(bus)
        self.font = font                    # the SoundFont of all parts that name none
        self.swing_unit = swing_unit        # 1.0 swings the eighths of a beat, 0.5 swings the sixteenths
        self.marks = marks or []            # [(bar, label), ...]: a long section is reported and drawn block by block
        self.pulse = pulse                  # beats on which the parts with a pump dip even where no kick plays
        self.stops: list[tuple] = []
        self.parts: list[Part] = []
        self.beats = self.meter * bars
        pts = [(0.0, float(tempo))] if isinstance(tempo, (int, float)) else [(float(a), float(b)) for a, b in tempo]
        self.tempo_pts = pts
        self._b = np.arange(-4, self.beats + 16.001, 1 / 48)
        bpm = np.interp(self._b, [p[0] for p in pts], [p[1] for p in pts])
        dt = np.concatenate([[0], (1 / 48) * 60 / ((bpm[1:] + bpm[:-1]) / 2)])
        s = np.cumsum(dt)
        self._s = s - np.interp(0.0, self._b, s)
        self._bpm = bpm
        self.chart = []
        if chart:
            t = 0.0
            for tok in chart.split():
                if tok == "|":
                    continue
                sym, _, d = tok.partition(":")
                d = float(d or self.meter)
                self.chart.append((t, d, sym))
                t += d

    def part(self, name, patch, **kw) -> Part:
        p = Part(self, name, patch, **kw)
        self.parts.append(p)
        return p

    def stop(self, a, z, keep=()):
        """Everybody is silent between two beats, except the parts named in keep. Only the reverb rings on."""
        if not a < z:
            raise ValueError(f"{self.name}: a stop from beat {a} to beat {z}")
        self.stops.append((a, z, (keep,) if isinstance(keep, str) else tuple(keep)))

    def time(self, beat):
        """Seconds from the first beat, for one beat or for an array of them"""
        t = np.interp(beat, self._b, self._s)
        return t if np.ndim(beat) else float(t)

    def beat(self, seconds):
        b = np.interp(seconds, self._s, self._b)
        return b if np.ndim(seconds) else float(b)

    def bpm(self, beat):
        return float(np.interp(beat, self._b, self._bpm))

    def warp(self, b):
        """Swing: move the off-beat to the given fraction of the swing unit (a beat, or half of one)."""
        if abs(self.swing - 0.5) < 1e-6:
            return b
        u = self.swing_unit
        b = b / u
        i = np.floor(b + 1e-9)
        f = b - i
        s = self.swing
        return float(u * (i + (f * 2 * s if f <= 0.5 else s + (f - 0.5) * 2 * (1 - s))))

    @property
    def seconds(self):
        return self.time(self.beats) + self.gap

    def chord_at(self, beat):
        for t, d, sym in self.chart:
            if t - 1e-6 <= beat < t + d - 1e-6:
                return sym
        return None
