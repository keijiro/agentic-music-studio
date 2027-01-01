"""Accompaniment from the chart of a section: chord rhythms, bass lines, arpeggios, held chords, chords under a tune, drums.

    s = Section("verse", bars=4, tempo=120, chart="Am9 | Fmaj9 | C6:2 G13sus | Am9")
    chords(s.part("ep", (0, 4)), 1, ["X--x--x-........", "..x---x-x-x-...."] * 2)
    bassline(s.part("bass", (0, 33)), 1, "R--r..8-R--5..a-" * 4)

Every function writes notes into a part and returns it. A pattern has one character for each step, a sixteenth unless `step` (in
beats) says otherwise: . is a rest, - holds the note before it, and spaces and | are ignored. A list holds one pattern or more for
each bar, and together they have to fill whole bars. Nothing rings over a change of the chord.
"""
from __future__ import annotations

from . import harmony
from .score import pitch

EDGE = 1e-6


def _chord(part, beat):
    """(start, end, symbol) of the chord that is written at a beat"""
    for t, d, sym in part.section.chart:
        if t - EDGE <= beat < t + d - EDGE:
            return t, t + d, sym
    raise ValueError(f"{part.section.name}/{part.name}: there is no chord at beat {beat:g} (bar {beat / part.section.meter + 1:.2f})")


def _steps(part, bar, pats, step, known):
    """-> [[beat, character, length with its ties]]"""
    out, t, where = [], part.at(bar), f"{part.section.name}/{part.name}"
    for pat in [pats] if isinstance(pats, str) else pats:
        text = "".join(pat.replace("|", " ").split())
        bars = len(text) * step / part.section.meter
        if not text or abs(bars - round(bars)) > EDGE:
            raise ValueError(f"{where}: {len(text)} steps do not fill whole bars: {pat!r}")
        for c in text:
            if c == "-":
                if out:
                    out[-1][2] += step
            elif c in known:
                out.append([t, c, step])
            elif c != ".":
                raise ValueError(f"{where}: {c!r} in {pat!r} is none of {known}")
            t += step
    return out


def _swell(steps, grow):
    """The loudness at every step. It rises by `grow` towards the end of the pattern, or falls if that is negative."""
    a, z = (steps[0][0], steps[-1][0]) if steps else (0, 0)
    return lambda t: 1 + grow * (t - a) / (z - a + 1)


def chords(part, bar, pats, vel=80, centre=64, lo=52, hi=78, grow=0.0, top=None, step=0.25):
    """A rhythm of chords that move as little as possible. X x o g: from accent to ghost   P p: the next chord, ahead of its time
    centre, lo, hi: where the chords lie   top: only so many of the highest voices"""
    weight = dict(X=1.16, x=1.0, o=0.8, g=0.5, P=1.16, p=1.0)
    steps, prev = _steps(part, bar, pats, step, "XxogPp"), None
    swell = _swell(steps, grow)
    for t, c, d in steps:
        _, z, sym = _chord(part, t)
        if c in "Pp" and z < part.section.beats - EDGE:
            _, z, sym = _chord(part, z)
        prev = harmony.inversion(sym, prev, centre, lo, hi)
        for p in sorted(prev)[-(top or len(prev)):]:
            part.add(t, min(d, z - t), p, min(124, vel * weight[c] * swell(t)))
    return part


def bassline(part, bar, pats, vel=94, floor=28, grow=0.0, step=0.25):
    """A bass line, written as degrees of the chord, from `floor` upwards.
    X R r: the root, or the bass note after a slash   8 octave   3 5 6 7: the third, fifth, sixth and seventh that the chord has
    n: the next root, ahead of its time   a A: a semitone below and above the next root   g: a ghost
    S: a root that slides into the note right after it, on a part with a glide"""
    steps, beats = _steps(part, bar, pats, step, "XRrS83567naAg"), part.section.beats
    swell, low = _swell(steps, grow), lambda pc: floor + (pc - floor) % 12
    loud = dict(X=1.12, R=1.12, S=1.12, r=0.88, g=0.45)
    degrees = {"3": (4, 3, 5), "5": (7, 6, 8), "6": (9, 7, 6), "7": (10, 11, 9, 7)}
    for t, c, d in steps:
        _, z, sym = _chord(part, t)
        root, q, bass = harmony.parse(sym)
        after = _chord(part, z) if z < beats - EDGE else None
        target = low(harmony.parse(after[2])[2] if after else bass)
        if c in degrees:
            p = low(root) + next((k for k in degrees[c] if k in harmony.Q[q][0]), 0)
        else:
            p = {"n": target, "a": target - 1, "A": target + 1, "8": low(bass) + 12}.get(c, low(bass))
        if c == "n" and after:
            z = after[1]
        part.add(t, min(d, z - t) * (0.5 if c == "g" else 1), p, min(124, vel * loud.get(c, 0.96) * swell(t)), "~" if c == "S" else "")
    return part


def arp(part, bar, bars, vel=78, centre=74, lo=60, hi=88, cell=(0, 2, 1, 3, 2, 4), step=0.25, group=3, pattern=None, grow=0.0):
    """An arpeggio. cell: which voice of the chord comes next, counted from the lowest and on into the next octave
    group: every so many notes there is an accent. Three, or a cell of six, turns against the four of the bar.
    pattern: a mask that goes round and round, with a . for every step that is left out"""
    prev, last, a, n = None, None, part.at(bar), round(bars * part.section.meter / step)
    for i in range(n):
        t = a + i * step
        here = _chord(part, t)
        if here != last:
            prev, last = harmony.inversion(here[2], prev, centre, lo, hi), here
        k = cell[i % len(cell)]
        if pattern is None or pattern[i % len(pattern)] != ".":
            part.add(t, step, prev[k % len(prev)] + 12 * (k // len(prev)), (vel + 14 * (i % group == 0)) * (1 + grow * i / n))
    return part


def hold(part, bar, bars, vel=84, centre=66, lo=54, hi=80):
    """Held chords. A note that two chords share is not struck again."""
    prev, a, z = None, part.at(bar), part.at(bar + bars)
    for t, d, sym in part.section.chart:
        t, end = max(t, a), min(t + d, z)
        # The chord that comes in early at the end of the block belongs to what follows.
        early = end - t < 0.6 and end > z - EDGE and z < part.section.beats - EDGE
        if end - t < EDGE or early:
            continue
        prev = harmony.inversion(sym, prev, centre, lo, hi)
        for p in prev:
            tied = next((n for n in part.notes if n.p == p and abs(n.t + n.d - t) < EDGE), None)
            if tied:
                tied.d += end - t
            else:
                part.add(t, end - t, p, vel)
    return part


def wall(part, bar, text, vel=92, size=5, lo=50, top=True, tr=0):
    """Chords under a tune (written as for `mel`), in its rhythm.   size: how many voices below it   top: the tune is heard as well"""
    first = len(part.notes)
    part.mel(bar, text, vel=vel, tr=tr)
    tune = part.notes[first:]
    del part.notes[first:]
    for n in tune:
        _, z, sym = _chord(part, n.t)
        for p in ([n.p] if top else []) + harmony.under(sym, n.p, size, lo):
            part.add(n.t, min(n.d, max(0.25, z - n.t)), p, n.v, n.tag)
    return part


def tumble(part, bar, count, start, beat=0.0, vel=88, step=0.25, up=False):
    """Fall down the stairs of the chords, or climb them: `count` notes, one chord tone after the other, from the pitch `start`."""
    p, t = pitch(start) if isinstance(start, str) else start, part.at(bar, beat)
    for i in range(count):
        tones = harmony.tones(_chord(part, t)[2])
        p = next(k for k in (range(p, p + 12) if up else range(p, p - 12, -1)) if k % 12 in tones)
        part.add(t, step, p, vel * (1.12 if i % 4 == 0 else 0.92))
        t, p = t + step, p + (1 if up else -1)
    return part


def drums(part, bar, bars, key, pats, vel=96):
    """A rhythm on one key, written as for `Part.grid`: one pattern for each bar, in turn. The length of a pattern sets its grid: four
    steps to a beat, or 6, 8 or 12 for finer ones."""
    pats = [pats] if isinstance(pats, str) else pats
    for i in range(bars):
        text = "".join(pats[i % len(pats)].replace("|", " ").split())
        step = part.section.meter / max(1, len(text))
        if not any(abs(step - 1 / k) < EDGE for k in (4, 6, 8, 12)):
            raise ValueError(f"{part.section.name}/{part.name}: {len(text)} steps are not one bar: {text!r}")
        part.grid(bar + i, text, key, vel=vel, step=step)
    return part
