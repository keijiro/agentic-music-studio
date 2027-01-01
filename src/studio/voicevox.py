"""A real singer: VOICEVOX Song (voicevox_core) sings the parts that name one in mix["singer"].

A "singing teacher" (style 6000) turns the score into phonemes, pitch and volume; the singer's own style turns those into
sound. Phrases are rendered one by one and cached. Models are found by paths.py (see README). Generated audio must be credited:
`used` collects the names, and studio.build writes them into the tags.
"""
from __future__ import annotations

import hashlib
import io
import re
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from scipy import signal

from .paths import BUILD, VOICEVOX as HOME
from .render import SR
from .voice import phoneme

CACHE = BUILD / "voice"
MODEL = HOME / "models" / "vvms" / "s0.vvm"      # from VVM 0.17.1; later s0 files lack the teacher, s1 needs a newer core
VERSION = "core0.17.2-vvm0.17.1-1"               # part of the cache key: raise it when model or method change
TEACHER = 6000
CEILING = 79        # the teacher's phrasing falls apart above G5, and the singer turns to noise
FPS = 93.75
PAD = 0.3           # seconds of rest around a phrase: room for the first consonant and the release
BREATH = 0.25       # a longer gap starts a new phrase
JOIN = 0.07         # a shorter gap is sung through
# name: (style id, key range adjustment: the teacher sings this much higher). The adjustments are those of the VOICEVOX editor, in its
# src/song/workaroundKeyRangeAdjustment.ts, except for ヒソヒソ (-9 there), which keeps the takes of older songs. A song can add
# any other style of s0.vvm, once its terms are read: "VOICEVOX:" and the name have to be enough for a credit.
SINGERS = {"四国めたん": (3002, -4), "四国めたん（あまあま）": (3000, -4), "四国めたん（ヒソヒソ）": (3037, -4),
           "四国めたん（セクシー）": (3004, -4), "春日部つむぎ": (3008, -2), "雨晴はう": (3010, 0), "波音リツ": (3009, -8),
           "冥鳴ひまり": (3014, -7), "九州そら": (3016, -7), "九州そら（あまあま）": (3015, -2), "WhiteCUL": (3023, -6)}
VOWELS = dict(a="ア", i="イ", u="ウ", e="エ", o="オ", N="ン")
used: set[str] = set()      # the singers heard since this was last cleared, without their styles
SPELL = {"を": "オ", "ヲ": "オ", "づ": "ズ", "ヅ": "ズ", "ぢ": "ジ", "ヂ": "ジ"}      # kana the core refuses


def available():
    if not MODEL.exists():
        return False
    try:
        import voicevox_core  # noqa: F401
    except ImportError:
        return False
    return True


@lru_cache(1)
def _engine():
    from voicevox_core.blocking import Onnxruntime, OpenJtalk, Synthesizer, VoiceModelFile
    lib = next((HOME / "onnxruntime" / "lib").glob("libvoicevox_onnxruntime.*"))
    syn = Synthesizer(Onnxruntime.load_once(filename=str(lib)), OpenJtalk(next((HOME / "dict").glob("open_jtalk*"))),
                      acceleration_mode="CPU", cpu_num_threads=6)
    with VoiceModelFile.open(MODEL) as m:
        syn.load_voice_model(m)
    return syn


def phrases(notes):
    """[(start, end, midi pitch, mora, dynamic)] in seconds -> monophonic phrases, tiny gaps closed, long marks spelt out."""
    ns, last = [list(n) for n in sorted(notes)], "a"
    for n in ns:
        c, v = phoneme(n[3], last)
        n[3] = VOWELS[last] if n[3] == "ー" else SPELL.get(n[3], n[3])
        last = last if c == "Q" else v
    for a, b in zip(ns, ns[1:]):
        if b[0] - a[1] < JOIN:
            a[1] = b[0]
    out = [ns[:1]]
    for a, b in zip(ns, ns[1:]):
        if b[0] - a[1] > BREATH:
            out.append([])
        out[-1].append(b)
    return out


def _bend(tags, lengths):
    """The pitch ornaments in semitones, frame by frame, shaped as in score.Part.events:  <  scoops in   >  falls off"""
    out = np.zeros(sum(lengths))
    end = 0
    for tag, n in zip(tags, lengths, strict=True):
        start, end = end, end + n
        t = np.arange(n) + 0.5
        if "<" in tag:
            out[start:end] -= 1.3 * np.clip(1 - t / min(0.11 * FPS, n * 0.4), 0, 1) ** 1.5
        if ">" in tag:
            out[start:end] -= 4 * np.clip((t / n - 0.55) / 0.45, 0, 1) ** 1.6
    return out


def _clean(x):
    """The model leaves a faint tone at exactly half its sampling rate. Put a zero there, a few dozen hertz wide."""
    r = 0.98
    return signal.lfilter([(1 + r) / 2, (1 + r) / 2], [1, r], x)


def _phrase(score, gain, style, adj, tune=None, tags=()):
    """score: [(frames, mora, pitch or None)], tags: the suffixes of each of them -> mono audio at SR"""
    # Teacher predictions vary between runs. Key by the tuning version so
    # repeated mixes reuse the same take, just as for unedited phrases.
    params = (VERSION, score, [round(g, 4) for g in gain], style, adj)
    if tune:
        params += (tune[0],)
    bent = any(c in tag for tag in tags for c in "<>")
    if bent:            # plain phrases keep the key, and so the take, that they had before ornaments were sung
        params += (("bend", *tags),)
    key = hashlib.sha256(repr(params).encode()).hexdigest()[:20]
    path = CACHE / f"{key}.wav"
    if not path.exists():
        from voicevox_core import Note, Score
        q = _engine().create_sing_frame_audio_query(
            Score([Note(d, m) if p is None else Note(d, m, key=p - adj) for d, m, p in score]), TEACHER)
        q.f0 = [f * 2 ** (adj / 12) for f in q.f0]
        if tune:
            tune[1](q, score)
        if bent:
            q.f0 = [float(f) for f in np.array(q.f0) * 2 ** (_bend(tags, [s[0] for s in score]) / 12)]
        g = np.convolve(np.pad(np.repeat(gain, [s[0] for s in score]), 4, mode="edge"), np.ones(9) / 9, "valid")
        q.volume = [float(a * b) for a, b in zip(q.volume, g, strict=True)]
        wav = _engine().frame_synthesis(q, style)
        CACHE.mkdir(parents=True, exist_ok=True)
        # Sections are built in parallel and may sing the same phrase at the same moment. The first take stays.
        with TemporaryDirectory(dir=CACHE) as folder:
            tmp = Path(folder) / path.name
            tmp.write_bytes(wav)
            if not path.exists():
                tmp.replace(path)
    x, sr = sf.read(io.BytesIO(path.read_bytes()), always_2d=True)
    k = np.gcd(SR, sr)
    return signal.resample_poly(_clean(x.mean(axis=1)), SR // k, sr // k)


def sing(notes, n, singer, tune=None, mouth=0):
    """notes: [(start, end, midi pitch, mora, dynamic)] in seconds of the stem -> stereo stem of n samples.
    A sixth item may hold the suffixes of the note. < and > bend its pitch after tune; accents belong into the dynamic.
    Optional tune is a (version, edit) pair. edit(query, score) edits phonemes, pitch and volume before score dynamics.
    tune can also select a pair by phrase start time (seconds in the stem).
    For layered vocals, singer(start, render) can combine render(name) takes of the same phrase.
    mouth: whole semitones by which the singer's mouth is smaller, and the voice younger and thinner; below 0 it is larger. The
    phrase is sung that much lower and more slowly, and played back faster, at the written pitch and time.
    """
    if mouth != int(mouth):
        raise ValueError(f"mouth has to be a whole number of semitones, not {mouth}")
    out, rate = np.zeros(n), Fraction(2 ** (mouth / 12)).limit_denominator(100)
    for ph in phrases(notes):
        # frames are counted from the start of the stem, so that rounding never accumulates
        f0 = round((ph[0][0] - PAD) * FPS)
        score, gain, tags, pos = [], [], [], 0
        at = lambda t: round((t * FPS - f0) * float(rate)) if mouth else round(t * FPS) - f0
        for a, b, p, mora, v, *tag in ph:
            i = max(pos, at(a))
            j = max(i + 2, at(b))
            if i > pos:
                score.append((i - pos, "", None))
                gain.append(gain[-1] if gain else v / 100)
                tags.append("")
            score.append((j - i, mora, p - int(mouth)))
            gain.append(v / 100)
            tags.append(tag[0] if tag else "")
            pos = j
        score.append((round(PAD * FPS * float(rate)), "", None))
        gain.append(gain[-1])
        tags.append("")
        start = ph[0][0]
        edit = tune(start) if callable(tune) else tune

        def render(name):
            style, adj = SINGERS[name]
            used.add(re.split("[（(]", name)[0])
            y = _phrase(score, gain, style, max(adj, max(x[2] for x in ph) - int(mouth) - CEILING), edit, tags)
            return signal.resample_poly(y, rate.denominator, rate.numerator) if mouth else y

        y = singer(start, render) if callable(singer) else render(singer)
        s = round(f0 * SR / FPS)
        a, b = max(0, s), min(n, s + len(y))
        out[a:b] += y[a - s:b - s]
    return np.repeat(out[:, None], 2, axis=1)
