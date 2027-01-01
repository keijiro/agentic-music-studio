"""Synthesis layer: instruments written in Python, for the sounds that a SoundFont does not have.

An instrument is a function that plays the performed notes of one part. It is given to the part as its synth:

    def blip(part, n, *, ring=0.2):
        return notes(part, n, lambda f, t, d, v, rng: panned(np.sin(TAU * f * t) * np.exp(-t / ring) * v, 0), 0.1)

    s.part("blip", (0, 80), synth=partial(blip, ring=0.3))

It returns n stereo samples that start PRE seconds before the first beat. EQ, effects and levels follow as usual. The patch of
the part is then only for the MIDI file, unless the instrument has an argument called stem: that one receives what the SoundFont
plays, to be layered or filtered.

What was played is kept in build/synth and read back until something changes: the notes, the tempo, the arguments, or the code
and the tables of the instrument and of everything that it calls. An instrument may therefore depend on its own part and
section only, and has to seed its random numbers.
"""
from __future__ import annotations

import hashlib
import re
import sys
import types
from functools import cache, partial
from pathlib import Path, PurePath
from tempfile import TemporaryDirectory

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

from . import voicevox
from .paths import BUILD
from .render import PRE, SR, length, read_stem, stem_midi

CACHE = BUILD / "synth"
TAU = 2 * np.pi


# ---- playing and remembering -------------------------------------------------------------------------------
class _Opaque(Exception):
    """Something that cannot be written into a cache key"""


@cache
def _engine():
    return hashlib.sha256(b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))).hexdigest()


def _foreign(v):
    """Code that is fixed by the version of the engine, of a library or of Python"""
    module = v.__name__ if isinstance(v, types.ModuleType) else getattr(v, "__module__", None) or ""
    if module.partition(".")[0] in (__package__, *sys.stdlib_module_names):
        return True
    file = v.__code__.co_filename if isinstance(v, types.FunctionType) else getattr(sys.modules.get(module), "__file__", None)
    return not file or "site-packages" in Path(file).parts


def _describe(v, seen):
    """A value as text that is the same in every run. Functions are described by their code and by all that it refers to."""
    if v is None or v is ... or isinstance(v, (bool, int, float, complex, str, bytes, np.generic, PurePath, re.Pattern, np.ufunc)):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return f"{type(v).__name__}({','.join(_describe(x, seen) for x in v)})"
    if isinstance(v, slice):                    # newer Pythons keep x[:, 0] as a constant
        return f"slice({_describe([v.start, v.stop, v.step], seen)})"
    if isinstance(v, (set, frozenset)):
        return f"set({','.join(sorted(_describe(x, seen) for x in v))})"
    if isinstance(v, dict):
        return f"dict({','.join(f'{_describe(k, seen)}:{_describe(x, seen)}' for k, x in v.items())})"
    if isinstance(v, np.ndarray) and not v.dtype.hasobject:
        return f"array({v.dtype},{v.shape},{hashlib.sha256(v.tobytes()).hexdigest()})"
    if isinstance(v, partial):
        return f"partial({_describe([v.func, v.args, v.keywords], seen)})"
    if isinstance(v, types.ModuleType):
        return v.__name__
    if hasattr(v, "__qualname__") and _foreign(v):
        return f"{v.__module__}.{v.__qualname__}"
    if isinstance(v, types.FunctionType):
        if id(v) in seen:
            return v.__qualname__
        seen.add(id(v))
        cells = {k: c.cell_contents for k, c in zip(v.__code__.co_freevars, v.__closure__ or ())}
        return f"def({_code(v.__code__, v.__globals__, seen)},{_describe([v.__defaults__, v.__kwdefaults__, cells], seen)})"
    if hasattr(v, "__wrapped__"):               # a function behind lru_cache
        return _describe(v.__wrapped__, seen)
    raise _Opaque(f"{type(v).__name__} {getattr(v, '__name__', '')}".strip())


def _code(code, known, seen):
    out = [code.co_code.hex(), repr((code.co_names, code.co_varnames, code.co_freevars, code.co_cellvars))]
    out += [_code(c, known, seen) if isinstance(c, types.CodeType) else _describe(c, seen) for c in code.co_consts]
    for name in code.co_names:
        if name in known:
            v = known[name]
            out.append(f"{name}={_describe(v, seen)}")
            if isinstance(v, types.ModuleType) and not _foreign(v):       # helpers.saw(...): look up saw in there
                out += [f"{name}.{k}={_describe(vars(v)[k], seen)}" for k in code.co_names if k in vars(v)]
    return ";".join(out)


def _key(part, stem):
    s = part.section
    music = [[a, b, p, v, n.t, n.d, n.v, n.tag, n.lyric] for a, b, p, v, n in part.played]
    about = [s.name, part.name, part.patch, music, s.meter, s.bars, s.tempo_pts, s.swing, s.swing_unit, s.chart, s.gap,
             stem and Path(stem).name, voicevox.SINGERS]
    text = f"{_engine()};{_describe(part.synth, set())};{_describe(about, set())}"
    return hashlib.sha256(stem_midi(part) + text.encode()).hexdigest()[:16]


def sound_file(part, stem=None):
    """Where the sound of a part with a synth is kept, whether it is there or not. Raises _Opaque if it cannot be kept."""
    return CACHE / f"{part.section.name}.{part.name}.{_key(part, stem)}.npz"


def play(part, stem=None):
    """The sound of a part with a synth -> stereo samples. stem: the file that the SoundFont played, for instruments that want it."""
    try:
        path = sound_file(part, stem)
    except _Opaque as e:
        print(f"!! {part.section.name}/{part.name}: its synth refers to an object ({e}) and has to play again in every build")
        path = None
    if path and path.exists():
        with np.load(path) as f:
            voicevox.used.update(f["voices"].tolist())
            return f["y"].astype(float)
    others = set(voicevox.used)
    voicevox.used.clear()
    y = np.asarray(part.synth(part, length(part), **({"stem": read_stem(stem)} if part.sampled else {})), np.float32)
    voices = sorted(voicevox.used)
    voicevox.used.update(others)
    if y.ndim != 2 or y.shape[1] != 2 or not np.isfinite(y).all():
        raise ValueError(f"{part.section.name}/{part.name}: the synth has to return finite stereo samples, not {y.shape}")
    if path:
        CACHE.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=CACHE) as folder:
            tmp = Path(folder) / path.name
            np.savez(tmp, y=y, voices=np.array(voices, dtype=str))
            tmp.replace(path)
    return y.astype(float)


# ---- time and place ----------------------------------------------------------------------------------------
def spot(t):
    """Seconds from the first beat -> index of the sample in a stem"""
    return round((PRE + t) * SR)


def clock(seconds):
    """The time at every sample of a sound of that length"""
    return np.arange(round(seconds * SR)) / SR


def beats(section, n):
    """The beat at every sample of a stem"""
    return section.beat(np.arange(n) / SR - PRE)


def along(section, n, points, log=False):
    """Automation over the samples of a stem: points = [(beat, value), ...]. log is for frequencies."""
    t, v = section.time(np.array([float(b) for b, _ in points])) + PRE, [float(v) for _, v in points]
    at = np.arange(n) / SR
    return np.exp(np.interp(at, t, np.log(v))) if log else np.interp(at, t, v)


def put(out, y, at):
    """Add a sound at a sample. What lies outside of the stem is cut."""
    a, b = max(0, at), min(len(out), at + len(y))
    if b > a:
        out[a:b] += y[a - at:b - at]


# ---- small tools -------------------------------------------------------------------------------------------
def ease(x):
    """0 to 1 with soft ends; anything outside of that range is held"""
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def hz(key):
    return 440 * 2 ** ((np.asarray(key, float) - 69) / 12)


def stereo(y):
    return np.repeat(y[:, None], 2, axis=1)


def panned(y, pan):
    """Mono -> stereo with equal power, pan from -1 to 1"""
    return y[:, None] * np.sqrt([1 - pan, 1 + pan])


def rms(x):
    return np.sqrt(np.mean(x ** 2) + 1e-12)


def layer(body, sample, amount):
    """Add a sample at a level relative to the body, whatever its own gain is."""
    return body + sample * amount * rms(body) / rms(sample)


# ---- oscillators -------------------------------------------------------------------------------------------
def saw(f, phase=0.0):
    """Band-limited sawtooth (polyBLEP). f has one frequency for every sample, and may have one row for each voice."""
    dt = np.asarray(f) / SR
    p = (phase + np.cumsum(dt, axis=-1)) % 1
    y = 2 * p - 1
    u = p / dt
    y -= np.where(u < 1, 2 * u - u * u - 1, 0)
    u = (p - 1) / dt
    y -= np.where(u > -1, u * u + 2 * u + 1, 0)
    return y


def pulse(f, duty=0.25, phase=0.0):
    return 0.5 * (saw(f, phase) - saw(f, phase + duty))


def unison(f, rng, voices, detune, sides=0.95):
    """Detuned saws spread over the stereo field, alternately left and right. detune: semitones of the outermost voices"""
    c = np.linspace(-1, 1, voices)
    y = saw(f * 2 ** (detune * c * np.abs(c) ** 0.3 / 12)[:, None], rng.random((voices, 1)))
    gain, pan = np.where(np.abs(c) < 0.01, 1.0, 0.62), sides * c * (-1.0) ** np.arange(voices)
    return y.T @ (gain[:, None] * np.sqrt(np.stack([1 - pan, 1 + pan], axis=1)))


# ---- playing the notes of a part ---------------------------------------------------------------------------
def notes(part, n, tone, release, seed=5):
    """Polyphonic: add up tone(frequency, time, duration, velocity, rng) -> stereo, for every note. time runs on for release
    seconds after the duration and is faded there; velocity is 1 at 100."""
    rng, out = np.random.default_rng(seed), np.zeros((n, 2))
    for a, b, key, v, _ in part.played:
        d = b - a
        t = clock(d + release)
        put(out, tone(float(hz(key)), t, d, v / 100, rng) * ease((d + release - t) / release)[:, None], spot(a))
    return out


def line(part, n, glide=0.012, attack=0.002, release=0.012, slide=False):
    """Monophonic, sample by sample -> frequency, amplitude, age of the note, velocity (1 at 100).
    With slide, a note that is still held when the next one starts is not struck again."""
    key, amp, age, vel = np.zeros(n), np.zeros(n), np.full(n, 9.0), np.full(n, 0.8)
    ps = part.played
    key[:] = ps[0][2]
    for j, (a, b, k, v, _) in enumerate(ps):
        i = max(0, spot(a))
        z = min(n, spot(min(b, ps[j + 1][0]) if j + 1 < len(ps) else b))
        t = np.arange(n - i) / SR
        into = slide and j > 0 and ps[j - 1][1] > a + 0.01
        out = slide and j + 1 < len(ps) and b > ps[j + 1][0] + 0.01
        key[i:] = k
        if not into:
            age[i:], vel[i:] = t, v / 100
        if z > i:
            t = t[:z - i]
            amp[i:z] = (1 if into else np.minimum(1, t / attack)) * (1 if out else np.minimum(1, ((z - i) / SR - t) / release))
    c = 1 - np.exp(-1 / (glide * SR))
    key = signal.lfilter([c], [1, c - 1], key, zi=[key[0] * (1 - c)])[0]
    return hz(key), amp, age, vel


# ---- shaping -----------------------------------------------------------------------------------------------
def moving(x, cutoff, q=0.8, high=False, block=48):
    """Four-pole resonant low-pass (or high-pass) whose cutoff, one value per sample, is updated every millisecond"""
    fc = np.clip(np.asarray(cutoff)[::block], 25, 17000)
    c, s = np.cos(TAU * fc / SR), np.sin(TAU * fc / SR)
    sos = np.empty((len(fc), 2, 6))
    for k, res in enumerate((0.54, q)):
        al = s / (2 * res)
        edge = (1 + c) / 2 if high else (1 - c) / 2
        mid = -(1 + c) if high else 1 - c
        sos[:, k] = np.stack([edge, mid, edge, 1 + al, -2 * c, 1 - al], axis=1) / (1 + al)[:, None]
    y, state = np.empty_like(x), np.zeros((2, 2, *x.shape[1:]))
    for i, bands in enumerate(sos):
        a = slice(i * block, (i + 1) * block)
        y[a], state = signal.sosfilt(bands, x[a], axis=0, zi=state)
    return y


def saturate(x, push, bias=0.0):
    """Push a signal of any level into a tanh curve, at four times the sampling rate. push in dB; bias adds even harmonics."""
    on = np.abs(x) > 1e-5
    ref = 2.2 * np.sqrt(np.mean(x[on] ** 2)) if on.any() else 1.0
    y = signal.resample_poly(x / ref, 4, 1, axis=0) * 10 ** (push / 20)
    return signal.resample_poly(np.tanh(y + bias) - np.tanh(bias), 1, 4, axis=0)[:len(x)]


def squash(x, depth=0.5, low=220, high=2600, top=15.0):
    """Multiband compression from above and from below: each of three bands is pulled towards its own usual level. The tails
    come up, the peaks come down, and the sound stands as a wall. top: the most that a band is raised, in dB before depth"""
    lo = signal.sosfiltfilt(signal.butter(2, low, output="sos", fs=SR), x, axis=0)
    hi = signal.sosfiltfilt(signal.butter(2, high, "highpass", output="sos", fs=SR), x, axis=0)
    out, hop = np.zeros_like(x), 48
    for band, share in ((lo, 0.7), (x - lo - hi, 1.0), (hi, 1.15)):
        m = len(band) // hop + 1
        p = np.pad((band ** 2).mean(axis=1), (0, m * hop - len(band))).reshape(m, hop).mean(axis=1)
        level, e = np.empty(m), 0.0
        for i, v in enumerate(p):
            e += (v - e) * (0.18 if v > e else 0.022)       # about 5 ms up and 45 ms down
            level[i] = e
        level = 10 * np.log10(level + 1e-12)
        usual = np.percentile(level[level > level.max() - 45], 65)
        gain = np.where(level > usual, (usual - level) * 0.75, np.minimum((usual - level) * 0.6, top))
        gain -= np.maximum(0, usual - 32 - level) * 0.9     # silence stays silence
        g = 10 ** (depth * share * uniform_filter1d(gain, 3) / 20)
        out += band * np.interp(np.arange(len(x)), np.arange(m) * hop, g)[:, None]
    return out


def sway(section, n, wob, sharp=0.22):
    """The breathing of held chords: wob = [(from beat, to beat, pulses per beat, depth), ...] -> gain for every sample.
    Every pulse swells fast and falls away slowly, so that it pushes the beat along."""
    b, g = beats(section, n), np.ones(n)
    for a, z, rate, depth in wob:
        m = (b >= a) & (b < z)
        p = ((b[m] - a) * rate) % 1
        g[m] = 1 - depth * (1 - ease(p / sharp) * (1 - ease((p - sharp) / (1 - sharp)) ** 0.8))
    return uniform_filter1d(g, 96)
