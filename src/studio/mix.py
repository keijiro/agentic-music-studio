"""Mix layer: EQ, dynamics, space and mastering in numpy. Parts are balanced by loudness, not by ear."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pyloudnorm as pyln
from scipy import signal
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from . import synth, voicevox
from .render import PRE, SR, length, read_stem
from .score import stress
from .voice import sing

db = lambda g: 10 ** (g / 20)
GHOST = 60          # the velocity up to which a stroke of the kick does not pump
CONSONANT = 0.15    # seconds: a voice begins that much before its note at the most
_meter = pyln.Meter(SR)


def lufs(x):
    if len(x) < SR * 0.5:
        x = np.pad(x, ((0, int(SR * 0.5)), (0, 0)))
    with np.errstate(divide="ignore"):
        v = _meter.integrated_loudness(x)
    return v if np.isfinite(v) else -70.0


# ---- EQ ----------------------------------------------------------------------------------------------------
def _biquad(kind, f, gain=0.0, q=0.707):
    w, a = 2 * np.pi * f / SR, 10 ** (gain / 40)
    c, al = np.cos(w), np.sin(w) / (2 * q)
    if kind == "hp":
        b, d = [(1 + c) / 2, -(1 + c), (1 + c) / 2], [1 + al, -2 * c, 1 - al]
    elif kind == "lp":
        b, d = [(1 - c) / 2, 1 - c, (1 - c) / 2], [1 + al, -2 * c, 1 - al]
    elif kind == "pk":
        b, d = [1 + al * a, -2 * c, 1 - al * a], [1 + al / a, -2 * c, 1 - al / a]
    else:
        s = 2 * np.sqrt(a) * al
        k = 1 if kind == "ls" else -1
        b = [a * ((a + 1) - k * (a - 1) * c + s), 2 * k * a * ((a - 1) - k * (a + 1) * c), a * ((a + 1) - k * (a - 1) * c - s)]
        d = [(a + 1) + k * (a - 1) * c + s, -2 * k * ((a - 1) + k * (a + 1) * c), (a + 1) + k * (a - 1) * c - s]
    return np.array([*b, *d]) / d[0]


def eq(x, bands):
    """bands: ("hp", 80) ("lp", 9000) ("pk", 2500, +2, q) ("ls", 200, -3) ("hs", 8000, +2)"""
    if not bands:
        return x
    return signal.sosfilt(np.array([_biquad(*b) for b in bands]), x, axis=0)


# ---- dynamics ----------------------------------------------------------------------------------------------
def comp(x, thr=-18, ratio=3, att=0.008, rel=0.12, makeup=0.0, knee=6.0):
    n = 32
    m = len(x) // n + 1
    p = np.pad(np.abs(x).max(axis=1), (0, m * n - len(x))).reshape(m, n).max(axis=1)
    lev = 20 * np.log10(p + 1e-9)
    over = lev - thr
    gr = np.where(over <= -knee / 2, 0, np.where(over >= knee / 2, over, (over + knee / 2) ** 2 / (2 * knee))) * (1 / ratio - 1)
    a, r = np.exp(-n / SR / att), np.exp(-n / SR / rel)
    out, g = np.empty(m), 0.0
    for i, t in enumerate(gr):
        k = a if t < g else r
        g = k * g + (1 - k) * t
        out[i] = g
    gain = np.interp(np.arange(len(x)), np.arange(m) * n, out)
    return x * db(gain + makeup)[:, None]


def drive(x, amount):
    """Soft saturation at 2x oversampling. amount in dB of push into the curve."""
    if not amount:
        return x
    ref = np.sqrt(np.mean(x ** 2) + 1e-12) * 4
    y = signal.resample_poly(x / ref, 2, 1, axis=0) * db(amount)
    y = np.tanh(y) / db(amount * 0.6)
    return signal.resample_poly(y, 1, 2, axis=0)[:len(x)] * ref


def limiter(x, ceiling=-1.0, look=0.004, rel=0.08):
    """The gain of a look-ahead limiter working on 4x oversampled peaks"""
    c = db(ceiling)
    pk = np.abs(signal.resample_poly(x, 4, 1, axis=0)).max(axis=1)[:len(x) * 4].reshape(-1, 4).max(axis=1)
    pk = np.maximum(pk, np.abs(x).max(axis=1))
    need = np.minimum(1.0, c / np.maximum(pk, 1e-9))
    n = int(look * SR)
    hold = -maximum_filter1d(-need, 2 * n + 1)
    # smooth release in the control domain, then a box for the attack
    step = 48
    m = len(hold) // step + 1
    low = np.pad(hold, (0, m * step - len(hold)), constant_values=1).reshape(m, step).min(axis=1)
    k, g, out = np.exp(-step / SR / rel), 1.0, np.empty(m)
    for i, t in enumerate(low):
        g = t if t < g else k * g + (1 - k) * t
        out[i] = g
    env = np.minimum(np.repeat(out, step)[:len(hold)], hold)
    return uniform_filter1d(env, n)


def limit(x, ceiling=-1.0, look=0.004, rel=0.08):
    return np.clip(x * limiter(x, ceiling, look, rel)[:, None], -db(ceiling), db(ceiling))


def duck(x, times, depth, rel=0.16):
    """A hard side chain: cut the gain at each time (seconds in the stem) and let it recover. For a smooth one see pump."""
    t = np.arange(len(x)) / SR
    g = np.ones(len(x))
    for a in times:
        i, j = int(max(0, a - 0.004) * SR), int(min(t[-1], a + rel * 2.5) * SR)
        if j > i:
            u = (t[i:j] - a) / rel
            g[i:j] = np.minimum(g[i:j], 1 - depth * np.where(u < 0, 1, np.exp(-np.maximum(u, 0) ** 1.6 * 1.8)))
    return x * g[:, None]


def pump(section, n, times, depth, back):
    """A smooth side chain -> gain for n samples, which closes in the 6 ms before each time (seconds in the stem) and swells back
    over `back` beats. The slow return is what makes sustained chords and basses dance."""
    if not (0 <= depth <= 1 and back > 0):
        raise ValueError(f"pump takes a depth from 0 to 1 and a number of beats, not {(depth, back)}")
    g, rise = np.zeros(n), round(0.006 * SR)
    for a in times:
        rel = max(0.03, back * 60 / section.bpm(section.beat(a - PRE)))
        t = np.arange(-rise, round(rel * SR)) / SR
        shape = np.where(t < 0, synth.ease(1 + t / 0.006), 1 - synth.ease((t - 0.018) / (rel - 0.018)) ** 0.8)
        i = round(a * SR) - rise
        u, v = max(0, i), min(n, i + len(shape))
        if v > u:
            g[u:v] = np.maximum(g[u:v], shape[u - i:v - i])
    return 1 - depth * g


def hole(x, spans, depth):
    """Make room for a voice: take `depth` of the middle of the band, 600 to 3800 Hz, out of the centre during the spans (from, to)
    in seconds of the stem. The sides stay as they are, so the chords keep their width."""
    gate = np.zeros(len(x))
    for a, b in spans:
        gate[max(0, round((a - 0.04) * SR)):max(0, round((b + 0.05) * SR))] = 1
    gate = uniform_filter1d(gate, round(0.12 * SR))
    mid = signal.sosfiltfilt(signal.butter(2, [600, 3800], "bandpass", fs=SR, output="sos"), x.mean(axis=1))
    return x - (depth * gate * mid)[:, None]


def stopped(part, n, early=0.0):
    """The gain of a part in the stops of its section, for n samples. It closes in the 6 ms before a stop, and opens again when the
    part has something to play: what rang before the stop does not come back after it.
    early: how many seconds before its note a sound may begin"""
    sec, gain = part.section, np.ones(n)
    for a, z, keep in sec.stops:
        if part.name in keep:
            continue
        i, j = (synth.spot(sec.time(sec.warp(b) if part.swing else b)) for b in (a, z))
        # a note may start a little before its beat, and one that is held through the stop is there at its end
        later = [synth.spot(t - early) if k.t >= z - 1e-6 else j for t, _, _, _, k in part.played if k.t + k.d > z + 1e-6]
        m = round(0.006 * SR)
        xs, ys = [i - m, i], [1, 0]
        if later:
            j = max(min(later), i + m + 1)
            xs, ys = xs + [j - m, j], ys + [0, 1]
        gain *= synth.ease(np.interp(np.arange(n), xs, ys))
    return gain


# ---- voices ------------------------------------------------------------------------------------------------
# Effects for a part that VOICEVOX sings. They are made for the level at which it does, so they come first in `fx`.
def tame(x):
    """Pull back 2.2 to 4.5 kHz and the esses, only while they dominate."""
    dry, n = x.mean(axis=1), round(0.05 * SR)
    high = lambda *f: signal.sosfiltfilt(signal.butter(2, *f, fs=SR, output="sos"), x, axis=0)
    power = lambda y, n: uniform_filter1d(y.mean(axis=1) ** 2, n)
    band, air, whole = high([2200, 4500], "bandpass"), high(5700, "highpass"), uniform_filter1d(dry ** 2, n)
    excess = np.clip((power(band, n) - 0.12 * whole) / (whole + 1e-4), 0, 0.3)
    hiss = np.clip((power(air, n // 2) - 0.2 * whole) / (whole + 1e-4), 0, 0.35)
    return x - band * uniform_filter1d(1.2 * excess, n)[:, None] - air * hiss[:, None]


def sparkle(x, amount):
    """VOICEVOX ends at 12 kHz. New overtones of the upper voice fill the octave above it."""
    top = eq(x, [("hp", 3600), ("hp", 3600)])
    new = eq(synth.saturate(top, 16, bias=0.4), [("hp", 9000), ("hp", 9000), ("lp", 17000)])
    return x + new * amount * synth.rms(top) / synth.rms(new)


def spread(x):
    """Two short, slowly moving delays, one for each side: the doubles alone, made of a single take"""
    t, y, dry = np.arange(len(x)) / SR, np.empty_like(x), x.mean(axis=1)
    for c, (d, r) in enumerate(((0.011, 0.31), (0.018, 0.43))):
        y[:, c] = np.interp(t - d - 0.0010 * np.sin(2 * np.pi * r * t + c * 2), t, dry, left=0)
    return y


def double(x, amount, tone=(450, 10000)):
    """A wide double behind the voice"""
    return x + amount * eq(spread(x), [("hp", tone[0]), ("lp", tone[1])])


# ---- colour and movement -----------------------------------------------------------------------------------
def chorus(x, amount, rate=0.55, depth=0.0022, base=0.011):
    if not amount:
        return x
    n = np.arange(len(x), dtype=float)
    wet = np.zeros_like(x)
    for c in (0, 1):
        for v in (0, 1):
            lfo = np.sin(2 * np.pi * (rate * (1 + 0.27 * v)) * n / SR + np.pi * (c * 0.5 + v))
            wet[:, c] += np.interp(n - SR * (base + 0.006 * v + depth * lfo), n, x[:, c], left=0) * 0.5
    return x * (1 - amount * 0.35) + wet * amount


def sweep(x, pts, res=0.6, hp=False):
    """Time-varying low-pass (or high-pass): pts = [(seconds, cutoff_hz), ...] interpolated in octaves."""
    nper = 1024
    f, t, z = signal.stft(x.T, SR, nperseg=nper, noverlap=nper * 3 // 4)
    fc = 2 ** np.interp(t, [p[0] for p in pts], [np.log2(p[1]) for p in pts])
    r = np.log2(np.maximum(f, 1)[:, None] / fc[None, :])
    m = 1 / np.sqrt(1 + 2.0 ** (np.clip(-r if hp else r, -8, 8) * 7)) * (1 + res * np.exp(-(r / 0.22) ** 2))
    _, y = signal.istft(z * m[None], SR, nperseg=nper, noverlap=nper * 3 // 4)
    y = y.T
    return np.pad(y, ((0, max(0, len(x) - len(y))), (0, 0)))[:len(x)]


def crush(x, hold=4, bits=6):
    """Sample-and-hold plus quantising: an honest 8-bit console."""
    pk = np.abs(x).max() + 1e-9
    y = np.repeat(x[::hold], hold, axis=0)[:len(x)] / pk
    q = 2 ** (bits - 1)
    return np.round(y * q) / q * pk


def tape_stop(x, start, dur):
    """Slow playback to a standstill between start and start+dur (seconds), silence afterwards."""
    a, n = int(start * SR), int(dur * SR)
    u = np.arange(n) / n
    pos = a + n * (u - u ** 2 / 2)
    y = np.zeros_like(x)
    y[:a] = x[:a]
    for c in (0, 1):
        y[a:a + n, c] = np.interp(pos, np.arange(len(x)), x[:, c]) * (1 - u ** 6)
    return y


def pan_width(x, pan, width):
    m, s = x.mean(axis=1), (x[:, 0] - x[:, 1]) / 2 * width
    a = (pan + 1) * np.pi / 4
    l, r = np.cos(a) * np.sqrt(2), np.sin(a) * np.sqrt(2)
    return np.stack([m * l + s * min(1, l), m * r - s * min(1, r)], axis=1)


# ---- space -------------------------------------------------------------------------------------------------
SPACES = {   # RT60 low, mid, high, air; pre-delay; early reflection spread; early level
    "hall": (2.6, 2.3, 1.5, 0.8, 0.028, 0.075, 0.55),
    "cathedral": (3.8, 3.4, 2.0, 0.9, 0.035, 0.10, 0.4),
    "chamber": (1.3, 1.25, 0.9, 0.55, 0.012, 0.045, 0.8),
    "club": (0.75, 0.8, 0.65, 0.4, 0.008, 0.030, 1.0),
    "plate": (1.5, 1.7, 1.5, 1.0, 0.018, 0.020, 0.3),
    "room": (0.45, 0.45, 0.4, 0.3, 0.004, 0.018, 1.0),
}


@lru_cache
def impulse(space):
    lo, mid, hi, air, pre, spread, early = SPACES[space]
    rng = np.random.default_rng(56)
    n = int(max(lo, mid) * 1.15 * SR)
    t = np.arange(n) / SR
    noise = rng.normal(size=(n, 2))
    edges, ir = [90, 350, 2500, 7000], np.zeros((n, 2))
    for i, rt in enumerate((lo, mid, hi, air)):
        band = [edges[i], edges[i + 1]] if i < 3 else [edges[i], 15000]
        sos = signal.butter(2, band, "bandpass", fs=SR, output="sos")
        ir += signal.sosfilt(sos, noise, axis=0) * (10 ** (-3 * t / rt))[:, None]
    ir *= (1 - np.exp(-t / (spread * 0.5)))[:, None]
    ir /= np.sqrt((ir ** 2).sum(axis=0))
    er = np.zeros((n, 2))
    for c in (0, 1):
        for d in np.sort(rng.uniform(0.15, 1, 9)) * spread:
            er[int(d * SR), c] += rng.choice([-1, 1]) * (1 - 0.7 * d / spread)
    er = eq(er, [("lp", 7000), ("hp", 200)])
    er /= np.sqrt((er ** 2).sum(axis=0))
    out = ir + er * early * 0.6
    out = np.pad(out, ((int(pre * SR), 0), (0, 0)))
    return out / np.sqrt((out ** 2).sum(axis=0))


def reverb(x, space):
    ir = impulse(space)
    m = eq(x, [("hp", 160)])
    cross = np.stack([m[:, 0] * 0.8 + m[:, 1] * 0.2, m[:, 1] * 0.8 + m[:, 0] * 0.2], axis=1)
    return signal.fftconvolve(cross, ir, axes=0)


def echo(x, seconds, feedback, amount, tone=(300, 4500)):
    """Ping-pong delay."""
    y = np.zeros((len(x) + int(seconds * SR * 8), 2))
    src = eq(np.repeat(x.mean(axis=1)[:, None], 2, axis=1), [("hp", tone[0]), ("lp", tone[1])])
    for k in range(1, 8):
        g = amount * feedback ** (k - 1)
        if g < 0.01:
            break
        i = int(k * seconds * SR)
        side = np.array([1.0, 0.25]) if k % 2 else np.array([0.25, 1.0])
        y[i:i + len(x)] += src * g * side
    return y


def throw(x, spans, seconds, feedback, amount, tone=(400, 4200), tuck=0.6):
    """Delay throw: only what sounds inside the spans [(start, end), ...] (seconds of the stem) is sent to the echo.
    The repeats step back by `tuck` while the source sounds, and bloom in its rests. Returns a longer buffer."""
    gate = np.zeros(len(x))
    for a, b in spans:
        gate[max(0, int(a * SR)):max(0, int(b * SR))] = 1
    y = echo(x * uniform_filter1d(gate, int(0.04 * SR))[:, None], seconds, feedback, amount, tone)
    env = uniform_filter1d(np.abs(x).max(axis=1), int(0.12 * SR))
    env = np.clip(env / (np.percentile(env[env > env.max() * 0.05], 60) + 1e-9), 0, 1)
    y[:len(x)] *= (1 - tuck * env)[:, None]
    y[:len(x)] += x
    return y


def octave_up(x, grain=4096):
    """Granular pitch shift by an octave. Flutters on its own; meant to be heard through a long reverb."""
    src = np.pad(eq(x, [("lp", 9000), ("lp", 9000)]), ((0, 2 * grain), (0, 0)))
    w, y = np.hanning(grain)[:, None], np.zeros((len(x) + grain, 2))
    for i in range(0, len(x), grain // 2):
        y[i:i + grain] += src[i:i + 2 * grain:2] * w
    return y[:len(x)]


def shimmer(x, amount, space="cathedral"):
    """Reverb whose tail glows an octave above the source."""
    wet = reverb(eq(octave_up(x), [("hp", 500), ("lp", 7500)]), space) * amount
    wet[:len(x)] += x
    return wet


def add(dst, src, at=0):
    a, b = max(0, at), min(len(dst), at + len(src))
    if b > a:
        dst[a:b] += src[a - at:b - at]


# ---- section and song --------------------------------------------------------------------------------------
def needs_stem(part):
    """False if a synth or VOICEVOX makes the whole sound of a part: there is no use in rendering its patch then"""
    sung = part.mix.get("singer") and any(n.lyric for n in part.notes)
    return part.sampled and not (sung and voicevox.available())


def mix_section(sec, stems):
    """-> (stereo buffer starting PRE seconds before the downbeat, {part: processed stem}, the same without vocals)
    Leaves the VOICEVOX singers that were heard in each part, its effects included, in part.voices, and what a part sang, before
    its effects and in mono, in part.sung."""
    n = int((sec.seconds + PRE + 9) * SR)
    dry, send, solo = np.zeros((2, n, 2)), np.zeros((2, n, 2)), {}
    kicks = [PRE + e[0] for p in sec.parts if p.name.startswith("kick") for e in p.events() if e[2] == "on"]
    beats = [PRE + a for p in sec.parts if p.name.startswith("kick") for a, _, _, v, _ in p.played if v > GHOST]
    beats += [PRE + sec.time(b) for b in sec.pulse]
    leads = {p.name: [(a + PRE, b + PRE) for a, b, *_ in p.played] for p in sec.parts if p.mix.get("lead") and p.name in stems}
    for p in sec.parts:
        if p.name not in stems:
            continue
        m = p.mix
        voicevox.used.clear()
        sung = [(a + PRE, b + PRE, q, k.lyric) for a, b, q, _, k in getattr(p, "played", []) if k.lyric]
        if p.synth:
            if m.get("singer"):
                raise ValueError(f"{sec.name}/{p.name} has both a synth and a singer")
            x = synth.play(p, stems[p.name])
        elif sung and m.get("singer") and voicevox.available():
            x = voicevox.sing([(a + PRE, b + PRE, q, k.lyric, max(1, k.v + stress(k.tag)), k.tag)
                               for a, b, q, _, k in p.played if k.lyric], length(p), m["singer"], m.get("tune"), m.get("mouth", 0))
        else:
            x = read_stem(stems[p.name])
            if sung:
                if m.get("singer"):
                    print(f"!! {p.name}: VOICEVOX is not installed (see README), using the formant guide vocal")
                x = sing(x, sung)
        p.sung = x.mean(axis=1).astype(np.float32) if sung and not p.synth else None
        x = eq(x, m["eq"])
        if m["comp"]:
            x = x / (np.abs(x).max() + 1e-9) * 0.7
            x = comp(x, *m["comp"])
        x = chorus(drive(x, m["drive"]), m["chorus"])
        for f in m["fx"]:
            x = f(x)
        x = pan_width(x, m["pan"], m["width"])
        x = x * db(m["level"] - 20 - lufs(x))
        if m["duck"]:
            x = duck(x, kicks, m["duck"])
        buf = np.zeros((n, 2))
        add(buf, x)
        if m["delay"]:
            time, fb, amt = m["delay"]
            add(buf, echo(x, time * 60 / sec.bpm(sec.beats / 2), fb, amt))
        # All of these act on what goes to the reverb as well.
        for points in p.fades:
            buf *= db(synth.along(sec, n, points))[:, None]
        if m["pump"]:
            buf *= pump(sec, n, beats, *m["pump"])[:, None]
        room = [span for name, spans in leads.items() if name != p.name for span in spans]
        if m["hole"] and room:
            buf = hole(buf, room, m["hole"])
        if sec.stops:
            buf *= stopped(p, n, CONSONANT if voicevox.used or p.sung is not None else 0.0)[:, None]
        k = int(bool(m.get("vocal")))
        # Apply section-specific rides after loudness matching and before summing.
        automate = m.get("automation")
        send[k] += automate(buf, m["rev"]) if automate else buf * m["rev"]
        dry[k] += buf
        solo[p.name] = buf.astype(np.float32)
        p.voices = sorted(voicevox.used)
    both = []
    for k in (0, 1):
        o = dry[k].copy()
        if send[k].any():
            add(o, reverb(send[k], sec.space) * sec.wet)
        both.append(o)
    out, band = both[0] + both[1], both[0]
    for f in sec.bus:
        out, band = f(out), f(band)
    body = out[int(PRE * SR):int((PRE + sec.seconds) * SR)]
    g = db(sec.loud - lufs(body))
    return out * g, {k: v * np.float32(g) for k, v in solo.items()}, band * g


def assemble(sections, mixes):
    """Lay the sections on one timeline; reverb tails ring across the joins."""
    offs, t = [], 0.6
    for s in sections:
        offs.append(t)
        t += s.seconds
    out = np.zeros((int((t + 3.5) * SR), 2))
    for o, m in zip(offs, mixes):
        add(out, m, int((o - PRE) * SR))
    return out, offs


def master(x, target=-14.0, ceiling=-1.0):
    """-> (the master, the gain of its limiter)"""
    x = eq(x, [("hp", 28), ("pk", 280, -1.2, 0.8), ("hs", 9500, 1.5)])
    for _ in range(3):       # gain into the limiter until the integrated loudness lands on the target
        y = limit(x, ceiling)
        x = x * db(target - lufs(y))
    gain = limiter(x, ceiling)
    y = np.clip(x * gain[:, None], -db(ceiling), db(ceiling))
    f = int(3.0 * SR)
    y[-f:] *= np.linspace(1, 0, f)[:, None] ** 2
    return y, gain
