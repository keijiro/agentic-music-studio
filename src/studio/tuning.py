"""How VOICEVOX sings: the teacher's query, made clearer and given a manner.

    part.mix["tune"] = delivery(vib=0.15, scoop=0.3)

The teacher leaves some short vowels without any time, hurries over the first sound of a phrase, and misses a note here and there.
This repairs all three, and then shapes pitch and volume as the arguments say. Ornaments and accents need no mention here: voicevox.py
and the dynamics of the notes add them afterwards. Without mix["tune"] the teacher is sung as it is.
"""
from __future__ import annotations

from functools import partial

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .synth import ease
from .voicevox import FPS

TAKE = "studio-2"           # part of the cache key of every tuned phrase: raise it when tune changes
VOWELS = ("a", "i", "u", "e", "o", "A", "I", "U", "E", "O", "N", "cl")
# The longest consonants, in frames of 1/93.75 s. A sixteenth note has about ten, and the time comes out of the vowel before.
LONGEST = dict(s=8, sh=8, ts=7, ch=7, h=6, hy=6, f=6, k=6, ky=7, t=6, p=5, z=5, j=5, m=5, n=5, r=4, g=5, d=5, b=5, w=5, y=5)
SHARE = 0.56                # the most that a consonant may take of the two together
EARLY = 3                   # frames by which a vowel after a rest begins before its beat
USUAL = 0.17                # the volume of an ordinary vowel in the teacher's queries


def tune(q, score, *, keep, vib, rate, scoop, leap, snap, slide, level, even, hold):
    for a, b in zip(q.phonemes, q.phonemes[1:]):
        if a.phoneme in VOWELS and a.phoneme != "cl" and b.phoneme not in (*VOWELS, "pau"):     # a vowel or a rest keeps its beat
            spare = b.frame_length - min(LONGEST.get(b.phoneme, 99), max(3, int(SHARE * (a.frame_length + b.frame_length))))
            if spare > 0:
                a.frame_length += spare
                b.frame_length -= spare
        # The model needs about 20 ms to open a vowel without a consonant. Begin in the rest, to be there on the beat.
        if a.phoneme == "pau" and b.phoneme in VOWELS and b.phoneme != "cl" and a.frame_length >= 8:
            a.frame_length -= EARLY
            b.frame_length += EARLY
    slots, end = [], 0
    for ph in q.phonemes:
        start, end = end, end + ph.frame_length
        if ph.phoneme in VOWELS:
            slots.append((start, end, ph.phoneme))
    keys = [p for _, _, p in score if p is not None]
    raw = 69 + 12 * np.log2(np.maximum(q.f0, 1) / 440)
    volume = np.maximum(q.volume, 0)
    pitch, bend, voiced = np.full(len(raw), float(keys[0])), np.zeros(len(raw)), np.array(q.f0) > 0

    # An opening consonant of two or three frames is lost behind the drums: borrow time from the rest before it.
    pause, onset = q.phonemes[:2]
    if pause.phoneme == "pau" and onset.phoneme in ("k", "t", "f", "h", "s", "sh", "ts", "p", "ch", "ky"):
        want = 6 if onset.phoneme in ("k", "t", "p", "ky") else 8
        if onset.frame_length < want < pause.frame_length:
            a = slots[0][0]
            pause.frame_length -= want - onset.frame_length
            onset.frame_length = want
            volume[a - want:a] = np.maximum(volume[a - want:a], np.linspace(0.02, 0.10, want))

    for i, ((a, b, sound), key) in enumerate(zip(slots, keys, strict=True)):
        before = slots[i - 1][1] if i else 0
        fresh = a - before >= 12
        last = i == len(slots) - 1 or slots[i + 1][0] - b >= 12
        pitch[(before + a) // 2 + 1:] = key
        if sound == "cl" or a == b:
            continue
        t = (np.arange(b - a) + 0.5) / FPS
        left = (b - a) / FPS - t
        if fresh:
            bend[a:b] -= scoop * (1 - ease(t / 0.06))
        elif key - keys[i - 1] >= 3:
            bend[a:b] += leap * np.exp(-((t - 0.05) / 0.03) ** 2)
        bend[a:b] += vib * np.sin(2 * np.pi * rate * t) * ease((t - 0.26) / 0.3) * ease(left / 0.1)
        voiced[a:b] = True
        body = volume[a:b]
        target = USUAL * (max(np.median(body), 0.03) / USUAL) ** (1 - even) * level
        body += ease(t / 0.022) * ease(left / (0.05 if last else 0.022)) * (target - body) * hold
        body *= 1.10 - snap * 0.40 * ease(t / 0.15)
        if last:
            body *= 0.25 + 0.75 * ease(left / (0.05 + 0.06 * (1 - snap)))

    if slide:
        pitch = gaussian_filter1d(pitch, slide * FPS)
    detail = gaussian_filter1d(np.clip(raw - pitch, -1, 1), 1.5)
    pitch += gaussian_filter1d(bend, 0.8) + keep * detail
    q.f0 = np.where(voiced, 440 * 2 ** ((pitch - 69) / 12), 0).tolist()
    q.volume = volume.tolist()


STYLE = dict(keep=0.6, vib=0.25, rate=5.7, scoop=0.45, leap=0.25, snap=0.25, slide=0.018, level=1.0, even=0.5, hold=0.7)


def delivery(**style):
    """-> the (version, edit) pair for mix["tune"]
    keep: how much of the teacher's own pitch movement survives, 0 to 1   slide: time constant of a step in pitch, in seconds
    vib, rate: depth in semitones and speed in Hz of the vibrato, which long notes get after a quarter of a second
    scoop: semitones by which a phrase starts too low   leap: semitones by which a third or more upwards lands too high
    snap: 0 holds the vowels, 1 lets them fall away like a plucked string
    even: how much of the difference in level between the vowels is taken out   hold: the same for the swell inside of each, 0 to 1
    level: less than 1 is more than a fader, since the model sings with more breath then

    delivery(keep=0, vib=0, scoop=0, leap=0, slide=0) is as flat as a keyboard, for samples."""
    if unknown := style.keys() - STYLE.keys():
        raise TypeError(f"delivery has no {', '.join(sorted(unknown))}; it takes {', '.join(STYLE)}")
    style = {k: float(v) for k, v in (STYLE | style).items()}
    return f"{TAKE}{sorted(style.items())}", partial(tune, **style)
