"""Ready-made instruments for Part(synth=...): the electronic ones that GeneralUser GS plays weakly or does not have.

    s.part("bass", (0, 81), synth=partial(rubber, decay=0.2), level=-9, rev=0, eq=[("hp", 80)])

The defaults are a starting point. Every argument after the star is there to be changed for the song. Levels are of no
importance, since the mixer matches the loudness. The drums ignore the key of a note, but for the open hat: give each of them a
part of its own. All of them follow the velocity, most of them in tone as well. The sampler needs VOICEVOX, and a credit for its
singer.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from . import voicevox
from .mix import chorus, eq
from .score import morae
from .synth import (SR, TAU, along, clock, ease, hz, layer, line, moving, notes, panned, pulse, put, rms, saturate, saw, spot, squash,
                    stereo, sway, unison)
from .tuning import delivery
from .voice import phoneme


# ---- chords ------------------------------------------------------------------------------------------------
def saws(part, n, *, voices=7, detune=0.17, over=0.55, body=0.16, scoop=1.3, dark=900, bright=16500, floor=0.8, decay=0.25,
         into=0.018, wob=(), filt=None, wall=0.55, hiss=0.05, q=0.75, tail=0.05):
    """Supersaw chords. Two stacks an octave apart and a soft square below them; every chord slides up into its pitch, opens
    its filter and closes it down to the floor; then a multiband compressor, and at last the breathing.
    detune: semitones of the outermost voices   over: level of the upper octave   body: level of the square under the lowest note
    scoop, into: semitones below the pitch at first, and the seconds that the slide takes
    dark, bright: range of the filter in Hz   floor, decay: how far it stays open, 0 to 1, and the seconds until it is there
    filt: [(beat, factor), ...] moves the filter   wob: the breathing, see synth.sway   wall: depth of the compressor"""
    rng, env, out, struck = np.random.default_rng(5), np.zeros(n), np.zeros((n, 2)), {}
    for a, b, key, v, note in part.played:
        struck.setdefault(round(note.t, 4), []).append((a, b, key, v))
    for chord in struck.values():
        low = min(k for _, _, k, _ in chord)
        for a, b, key, v in chord:
            t = clock(b - a + tail)
            f = hz(key) * 2 ** (-scoop * np.exp(-t / into) / 12)
            y = unison(f, rng, voices, detune) + over * unison(2 * f, rng, 5, detune * 1.3, 1.0)
            if key == low:
                y += body * stereo(pulse(f / 2, 0.5))
            y *= (np.minimum(1, t / 0.002) * np.clip((b - a + tail - t) / tail, 0, 1) ** 1.5 * (v / 100) ** 1.3)[:, None]
            put(out, y, spot(a))
        a, b, _, v = chord[0]
        i, t = max(0, spot(a)), clock(b - a + tail)
        e = (floor + (1 - floor) * np.exp(-t / decay)) * min(1.0, v / 100)
        env[i:i + len(t)] = np.maximum(env[i:i + len(t)], e[:n - i])
    if hiss:
        out += rng.normal(size=(n, 2)) * uniform_filter1d(env, 200)[:, None] * hiss * out.std()
    g = sway(part.section, n, wob) if wob else np.ones(n)
    fc = dark * (bright / dark) ** (env * (0.55 + 0.45 * g))
    if filt:
        fc = fc * along(part.section, n, filt, log=True)
    out = moving(out, fc, q)
    return (squash(out, wall) if wall else out) * g[:, None]


def pad(part, n, *, attack=0.25, base=1500, filt=None, wob=(), voices=5, detune=0.13, release=0.4):
    """Soft detuned saws behind a low-pass filter at base, or at filt = [(beat, cutoff in Hz), ...]. wob: see synth.sway"""
    out = notes(part, n, lambda f, t, d, v, rng: unison(np.full(len(t), f), rng, voices, detune) * (ease(t / attack) * v)[:, None], release)
    fc = along(part.section, n, filt, log=True) if filt else np.full(n, float(base))
    g = sway(part.section, n, wob) if wob else np.ones(n)
    return chorus(moving(out, fc, 0.7), 0.35) * g[:, None]


# ---- small pitched things ----------------------------------------------------------------------------------
def glass(part, n, *, ring=0.75, bite=1.6, air=0.12):
    """A music box: the overtones of a free bar, and the pin that lets go of it.
    ring: decay in seconds   bite: level of the overtones   air: level of the pin"""
    def tone(f, t, d, v, rng):
        out = np.zeros((len(t), 2))
        for r, g, life in ((1, 1, 1), (2.756, 0.42 * bite * v, 0.32), (5.404, 0.24 * bite * v, 0.13), (8.93, 0.10 * bite * v, 0.05)):
            if r * f < 16000:
                for side in (-0.6, 0.6):
                    y = np.sin(TAU * r * f * (1 + 0.0008 * side) * t + rng.uniform(0, 0.5)) * np.exp(-t / (ring * life))
                    out += panned(y * g, side * (0.4 if r == 1 else 1))
        out += air * rng.normal(size=(len(t), 2)) * np.exp(-t / 0.004)[:, None]
        return out * (np.minimum(1, t / 0.0006) * v ** 1.4)[:, None]
    return notes(part, n, tone, 0.5)


def chip(part, n, *, duty=0.25, ring=0.0, vibrato=0.25, echo=0.0):
    """A pulse channel of an old console, in sixteen steps, with a late vibrato.
    ring: decay in seconds, 0 holds the note   echo: level of a second channel that repeats the first one after 3/4 of a beat"""
    def tone(f, t, d, v, rng):
        bend = vibrato * np.sin(TAU * 6.2 * t) * ease((t - 0.16) / 0.1)
        y = pulse(f * 2 ** (bend / 12), duty) * np.minimum(1, t / 0.0008) * v
        y *= np.exp(-t / ring) if ring else 0.72 + 0.28 * np.exp(-t / 0.05)
        return panned(np.round(y * 15) / 15 if v > 0.3 else y, 0)
    out = notes(part, n, tone, 0.008)
    if echo:
        k = round(0.75 * 60 / part.section.bpm(0) * SR)
        wet = np.zeros_like(out)
        wet[k:] = out[:-k] * echo
        out = out * np.sqrt([1.3, 0.7]) + wet * np.sqrt([0.4, 1.6])
    return out


def pluck(part, n, *, damp=5.0, ring=0.32, partials=18):
    """Harmonics that fade faster the higher they are: a filtered pluck without a filter. With a short ring, a harpsichord.
    ring: decay of the fundamental in seconds   damp: how much faster the others fade, less so in loud notes"""
    def tone(f, t, d, v, rng):
        h = np.arange(1, min(partials, int(15000 / f)) + 1)[:, None]
        y = np.sin(TAU * h * f * t + rng.uniform(0, 0.6, h.shape)) / h * np.exp(-t * (1 / ring + damp * (h - 1) * (1.5 - min(v, 1.2))))
        return panned(y.sum(axis=0) * np.minimum(1, t / 0.0015) * v ** 1.5, 0.6 * np.sin(f))
    return notes(part, n, tone, 0.12)


# ---- voices ------------------------------------------------------------------------------------------------
def _mora(mora, key, singer, seconds):
    """One sung mora, as flat as a keyboard -> its samples, all at one level, and how many of them come before the beat"""
    beat, flat = round(0.4 * SR), delivery(keep=0, vib=0, scoop=0, leap=0, snap=0, slide=0)
    y = voicevox.sing([(0.4, 0.4 + seconds, key, mora, 100)], round((seconds + 1) * SR), singer, flat)[:, :1]
    y = eq(y, [("hp", 170)])[:, 0]
    level, first = np.sqrt(np.maximum(uniform_filter1d(y ** 2, 240), 0)), beat - round(0.15 * SR)
    usual = np.median(level[beat + round(0.1 * SR):beat + round(0.5 * SR)])
    onset = first + np.argmax(level[first:beat + 1] > 0.02 * usual) if level[first:beat + 1].max() > 0.02 * usual else beat
    lead = max(round(0.012 * SR), beat - onset + round(0.004 * SR))         # consonants begin up to 90 ms before the beat
    y = y[beat - lead:beat + round(seconds * SR)]
    y = y * np.minimum(1, np.arange(len(y)) / 60) * np.minimum(1, np.arange(len(y))[::-1] / 900)
    return y / rms(y) * 0.1, lead


def sampler(part, n, *, words, singer="春日部つむぎ", mouth=0, tail=0.03, push=5, glide=0.0, wall=0.25, snap=0.75):
    """A VOICEVOX singer cut into morae, which are played at any pitch: chopped voices, scat, and with words="う", snap=0, tail=0.25
    a choir. Every beat that is struck takes the next mora of words, and a small っ is a rest. Each mora is recorded at the pitch
    that is needed, so that the voice stays the same; above voicevox.CEILING it gets younger.
    mouth: semitones by which the mouth is smaller   snap: how far a mora falls away after its attack   tail: release in seconds
    glide: seconds of the slide from the note before   push: saturation in dB   wall: depth of the compressor"""
    if not voicevox.available():
        raise RuntimeError("The sampler requires VOICEVOX Core and s0.vvm. See README.md.")
    spoken, last = [], "a"
    for mora in morae(words):
        c, last = phoneme(mora, last)
        spoken.append(None if c == "Q" else voicevox.VOWELS[last] if mora == "ー" else mora)
    if not any(spoken):
        raise ValueError(f"{part.section.name}/{part.name}: no kana in the words {words!r}")
    struck, recorded, out = {}, {}, np.zeros(n)
    for a, b, key, v, note in part.played:
        struck.setdefault(round(note.t, 4), []).append((a, b, key, v))
    chords = [struck[t] for t in sorted(struck)]
    for j, chord in enumerate(chords):
        mora = spoken[j % len(spoken)]
        for a, b, key, v in chord if mora else ():
            sung = min(key - round(mouth), voicevox.CEILING)
            k = 2 ** ((key - sung) / 12)
            need = (b - a + tail) * k
            take = mora, sung, singer, 0.8 if b - a < 0.5 and need < 0.75 else 2.6 if need < 2.5 else float(np.ceil(need)) + 1
            if take not in recorded:
                recorded[take] = _mora(*take)
            s, lead = recorded[take]
            m = round((b - a + tail) * SR + lead / k)
            t, bend = np.arange(m) / SR, np.zeros(m)
            if glide and j:
                bend = np.clip(max(x[2] for x in chords[j - 1]) - key, -5, 5) * np.exp(-t / glide)
            y = np.interp(np.cumsum(k * 2 ** (bend / 12)) - k, np.arange(len(s)), s, right=0)
            y *= 1 - snap * ease((t - lead / k / SR - 0.05) / 0.22)
            put(out, y * np.clip((m - np.arange(m)) / (tail * SR), 0, 1) * (v / 100) ** 1.2, spot(a) - round(lead / k))
    y = saturate(eq(stereo(out), [("hp", 200), ("hs", 6000, 1.5)]), push)
    return chorus(squash(y, wall) if wall else y, 0.3, rate=0.7, depth=0.0014)


# ---- bass: one note at a time ------------------------------------------------------------------------------
def sub(part, n, *, decay=1.1, glide=0.014, drop=0.5, warm=1.7):
    """An 808: a sine that falls into its pitch and slides where the notes overlap (~ or legato).
    drop: how far above the pitch it starts, 1 is an octave   warm: overtones for small speakers"""
    f, amp, age, vel = line(part, n, glide=glide, attack=0.005, release=0.025, slide=True)
    p = TAU * np.cumsum(f * (1 + drop * np.exp(-age / 0.014))) / SR
    return stereo(np.tanh(warm * np.sin(p) * (0.4 + 0.6 * np.exp(-age / decay)) * vel) * amp)


def rubber(part, n, *, low=130, peak=2600, decay=0.12, q=2.2, push=8, wob=(), filt=None):
    """The bass above the sub: two saws and a square, an octave lower, behind an elastic filter, saturated.
    low, peak, decay: the filter falls from peak to low in Hz   push: saturation in dB
    wob: the filter breathes instead, see synth.sway   filt: [(beat, factor), ...] moves it"""
    f, amp, age, vel = line(part, n, glide=0.018, slide=True)
    y = saw(f) + 0.8 * saw(f * 1.0065, 0.37) + 0.5 * pulse(f / 2, 0.5)
    e = np.clip(np.exp(-age / decay) * vel, 0, 1.1)
    if wob:
        g = sway(part.section, n, wob)
        e = np.where(g < 0.999, g * 0.85, e)
    fc = low * (peak / low) ** e
    if filt:
        fc = fc * along(part.section, n, filt, log=True)
    return stereo(saturate(moving(y * amp * vel, fc, q), push, bias=0.15))


# ---- drums -------------------------------------------------------------------------------------------------
def kick(part, n, *, tone=49, length=0.105, hard=2.2, knock=0.8, second=0.0):
    """A swept sine with a flat top, long enough to be felt and gone before the bass comes back.
    tone: final pitch in Hz   length: seconds   hard: how flat the top is   knock: level of the click
    second: level of a short second harmonic, for a more defined attack (0.27 with hard=1.5 is a good deal of it)"""
    t, out = clock(0.42), np.zeros(n)
    phase = TAU * (tone * t + 1.9 * (1 - np.exp(-t / 0.024)) + 0.85 * (1 - np.exp(-t / 0.0022)))
    body = np.tanh(hard * np.sin(phase) * np.exp(-(t / length) ** 1.9)) * ease(t / 0.0004)
    body += second * np.sin(2 * phase) * ease(t / 0.001) * np.exp(-t / 0.024)
    click = eq(np.random.default_rng(4).normal(size=(len(t), 1)), [("hp", 1900), ("lp", 10000)])[:, 0] * np.exp(-t / 0.0026)
    for a, _, _, v, _ in part.played:
        put(out, (body + knock * 0.35 * click) * (v / 110) ** 1.3, spot(a))
    return stereo(out)


def snare(part, n, *, stem, size=0.085, skin=1.0, sample=0.4, bright=13500):
    """A big backbeat: skin, wires, a flam of hands and a short burst of air, over the snare of the drum kit in the patch.
    size: decay of the wires in seconds   skin: level of the drum under them   sample: level of the kit   bright: low-pass in Hz"""
    rng, out, t = np.random.default_rng(12), np.zeros((n, 2)), clock(0.5)
    body = (np.sin(TAU * (201 * t + 1.1 * (1 - np.exp(-t / 0.008)))) + 0.45 * np.sin(TAU * 338 * t)) * np.exp(-t / 0.055)
    hands = sum(np.exp(-np.maximum(t - d, 0) / 0.006) * (t >= d) for d in (0, 0.009, 0.019)) * 0.32
    for a, _, _, v, _ in part.played:
        u = v / 110
        wires = eq(rng.normal(size=(len(t), 2)), [("hp", 1300), ("pk", 3900, 3, 0.9), ("lp", bright)])
        wires *= (0.55 * np.exp(-t / (size * (0.5 + 0.5 * u))) + hands * u)[:, None]
        put(out, (skin * body[:, None] + wires) * u ** 1.4 * ease(t / 0.0004)[:, None], spot(a))
    return np.tanh(1.3 * layer(out, stem, sample))


def clap(part, n, *, room=0.075):
    """Bursts of band-passed noise around the beat and a short room, whose decay is given in seconds. No two claps are the same."""
    rng, out, t = np.random.default_rng(9), np.zeros((n, 2)), clock(0.4)
    env = sum(np.where(t >= d, np.exp(-np.maximum(t - d, 0) / 0.0045), 0) for d in (0, 0.0105, 0.021)) * 0.8
    env = env + np.where(t >= 0.030, np.exp(-np.maximum(t - 0.030, 0) / room), 0) * 0.62
    for a, _, _, v, _ in part.played:
        y = eq(rng.normal(size=(len(t), 2)) * [1, 0.92], [("hp", 780), ("pk", 1400, 8, 1.3), ("lp", 11000)])
        put(out, y * env[:, None] * (v / 100) ** 1.3, spot(a - 0.012))
    return np.tanh(0.5 * out)


def snap(part, n):
    """Fingers, a few at a time: a dry click, and the hollow of the palm"""
    rng, out, t = np.random.default_rng(19), np.zeros((n, 2)), clock(0.14)
    for a, _, _, v, _ in part.played:
        y = eq(rng.normal(size=(len(t), 1)), [("hp", 1100), ("pk", rng.uniform(2100, 2700), 14, 3), ("lp", 9000)])[:, 0]
        y *= np.exp(-t / 0.011) + 0.10 * np.exp(-t / 0.05)
        put(out, panned(y * (v / 100) ** 1.3, rng.uniform(-0.2, 0.2)), spot(a))
        put(out, panned(y * 0.35 * (v / 100) ** 1.3, rng.uniform(-0.9, 0.9)), spot(a + rng.uniform(0.008, 0.014)))
    return out


def hats(part, n, *, stem, sample=0.3, closed=0.022, open_=0.12):
    """Six squares that share no harmonic, and noise, over the hats of the drum kit in the patch. The next stroke chokes the one
    before it. closed, open_: decay in seconds, open_ for A#2 (46) and closed for all other keys   sample: level of the kit"""
    rng, out, long = np.random.default_rng(21), np.zeros((n, 2)), clock(0.5)
    metal = sum(np.sign(np.sin(TAU * f * long)) for f in (2053, 3067, 3697, 5231, 6197, 8009)) / 6
    for i, (a, _, key, v, _) in enumerate(part.played):
        gap = part.played[i + 1][0] - a if i + 1 < len(part.played) else 0.4
        t = long[:round(min(0.42, max(0.02, gap + 0.004)) * SR)]
        ring = (open_ if key == 46 else closed) * rng.uniform(0.85, 1.15)
        y = eq((0.55 * metal[:len(t)] + 0.6 * rng.normal(size=len(t)))[:, None], [("hp", 7400), ("hp", 7400)])[:, 0]
        y *= np.minimum(1, t / 0.0008) * np.exp(-t / ring) * ease((t[-1] - t) / 0.005) * (v / 100) ** 1.7
        put(out, panned(y, rng.uniform(-0.35, 0.35)), spot(a))
    return layer(out, stem, sample)


# ---- transitions -------------------------------------------------------------------------------------------
def riser(part, n, *, down=False, tone=0.12, steps=False):
    """Every note is one sweep of noise with a pitch in it, as long as the note: up over two octaves to the octave above its key,
    or down. tone: level of the pitch   steps: it climbs in semitones"""
    rng, out = np.random.default_rng(8), np.zeros((n, 2))
    for a, b, key, v, _ in part.played:
        m = round((b - a) * SR)
        u = np.arange(m) / m
        w = 1 - u if down else u
        f = hz(key - 12 + (np.floor(24 * w) if steps else 24 * w))
        y = rng.normal(size=(m, 2)) * 0.3 + (tone * (saw(f) + saw(f * 1.01, 0.4)))[:, None]
        y *= (w ** (2.4 if down else 1.6) * np.minimum(1, (m - np.arange(m)) / 300))[:, None]
        put(out, moving(y, 300 * 40 ** w, 1.6) * v / 100, spot(a))
    return out


def impact(part, n, *, tone=34):
    """The arrival: a low tone that falls to `tone` Hz, and a wide burst of air. Its length does not depend on the note."""
    rng, out, t = np.random.default_rng(17), np.zeros((n, 2)), clock(2.6)
    for a, _, _, v, _ in part.played:
        boom = np.sin(TAU * (tone * t + 2.4 * (1 - np.exp(-t / 0.09)))) * np.exp(-t / 0.40)
        air = moving(rng.normal(size=(len(t), 2)), 11000 * np.exp(-t / 0.5) + 250, 0.7) * (0.35 * np.exp(-t / 0.6))[:, None]
        put(out, (stereo(boom) + air) * v / 100, spot(a))
    return out
