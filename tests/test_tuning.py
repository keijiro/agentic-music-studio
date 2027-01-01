"""The manner of the singer: what delivery does to the teacher's queries. No model is needed."""
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import soundfile as sf

from studio import voicevox
from studio.tuning import delivery
from studio.voicevox import FPS

FLAT = dict(keep=0, vib=0, scoop=0, leap=0, snap=0, slide=0)


def query(*phonemes, pitch=69.0, volume=0.17):
    """phonemes: "a12" is a vowel of twelve frames. pitch and volume are one number, or one for every frame."""
    ph = [SimpleNamespace(phoneme=p.rstrip("0123456789"), frame_length=int(p.lstrip("abcdefghijklmnopqrstuvwxyzN"))) for p in phonemes]
    n = sum(p.frame_length for p in ph)
    f0 = 440 * 2 ** ((np.broadcast_to(np.asarray(pitch, float), n) - 69) / 12)
    return SimpleNamespace(phonemes=ph, f0=f0.tolist(), volume=np.broadcast_to(np.asarray(volume, float), n).tolist())


def tuned(q, *keys, **style):
    """-> the lengths of the phonemes, the pitch in semitones and the volume. The score only matters for its keys."""
    delivery(**style)[1](q, [(28, "", None), *((1, "ら", k) for k in keys), (28, "", None)])
    return [p.frame_length for p in q.phonemes], 69 + 12 * np.log2(np.maximum(q.f0, 1e-3) / 440), np.array(q.volume)


class TuningTests(unittest.TestCase):
    def test_consonants_give_time_back(self):
        lengths, *_ = tuned(query("pau28", "r4", "a10", "s14", "a10", "pau28"), 69, 69)
        self.assertEqual(lengths, [28, 4, 16, 8, 10, 28])
        lengths, *_ = tuned(query("pau28", "r4", "a0", "k9", "a10", "pau28"), 69, 69)       # a vowel that was forgotten
        self.assertEqual(lengths, [28, 4, 4, 5, 10, 28])
        lengths, *_ = tuned(query("pau28", "r4", "a6", "ry12", "u10", "pau28"), 69, 69)     # has no limit but its share
        self.assertEqual(lengths, [28, 4, 8, 10, 10, 28])

    def test_vowels_and_rests_keep_their_beat(self):
        """Only consonants are shortened: a long vowel or a rest after a short note does not wait for it."""
        given = [28, 4, 8, 40, 30, 4, 6, 28]
        lengths, *_ = tuned(query("pau28", "r4", "e8", "N40", "pau30", "r4", "a6", "pau28"), 69, 69, 69)
        self.assertEqual(lengths, given)

    def test_opening_consonant_borrows_from_the_rest(self):
        lengths, _, volume = tuned(query("pau26", "k2", "a20", "pau28", volume=[0] * 28 + [0.17] * 20 + [0] * 28), 69)
        self.assertEqual(lengths, [22, 6, 20, 28])              # the vowel stays on the beat
        self.assertEqual(volume[21], 0)
        self.assertTrue((volume[22:28] > 0).all())

    def test_opening_vowel_is_there_on_the_beat(self):
        lengths, pitch, volume = tuned(query("pau28", "i5", "ts9", "u10", "pau28", volume=[0] * 28 + [0.17] * 24 + [0] * 28),
                                       69, 69, **FLAT)
        self.assertEqual(lengths, [25, 10, 7, 10, 28])
        np.testing.assert_allclose(pitch[25:30], 69, atol=1e-6)
        self.assertGreater(volume[28], 0.1)

    def test_flat(self):
        drift = 69 + np.sin(np.arange(28 + 4 + 40 + 4 + 40 + 28) / 9)
        _, pitch, _ = tuned(query("pau28", "r4", "a40", "r4", "a40", "pau28", pitch=drift), 69, 74, **FLAT)
        np.testing.assert_allclose(pitch[34:70], 69, atol=1e-6)
        np.testing.assert_allclose(pitch[78:114], 74, atol=1e-6)

    def test_arguments(self):
        def sing(*keys, **style):
            return tuned(query("pau28", "r4", "a60", "r4", "a60", "pau28"), *keys, **FLAT | style)[1]
        first, second = slice(32, 92), slice(96, 156)
        scooped = sing(69, 69, scoop=1)
        self.assertLess(scooped[32], 68.4)
        np.testing.assert_allclose(scooped[45:156], 69, atol=1e-3)              # only where the phrase begins
        self.assertGreater(sing(69, 74, leap=0.5)[second].max(), 74.3)
        np.testing.assert_allclose(sing(69, 71, leap=0.5)[second][3:], 71, atol=1e-3)      # a step is no leap
        wave = sing(69, 69, vib=0.5)[first] - 69
        self.assertLess(np.abs(wave[:22]).max(), 0.02)
        self.assertGreater(np.ptp(wave[30:]), 0.5)
        half = tuned(query("pau28", "r4", "a60", "pau28", pitch=69.8), 69, **FLAT | dict(keep=0.5))[1]
        np.testing.assert_allclose(half[40:80], 69.4, atol=1e-6)

    def test_levels(self):
        loud = [0.0] * 28 + [0.05] * 4 + [0.30] * 30 + [0.05] * 4 + [0.06] * 30 + [0.05] * 4 + [0.17] * 30 + [0.0] * 28
        def gap(**style):
            *_, v = tuned(query("pau28", "r4", "a30", "r4", "a30", "r4", "a30", "pau28", volume=loud), 69, 69, 69, **FLAT | style)
            return np.median(v[32:62]) / np.median(v[66:96])
        self.assertAlmostEqual(gap(even=0, hold=1), 5, delta=0.1)
        self.assertAlmostEqual(gap(even=0.5, hold=1), 5 ** 0.5, delta=0.1)
        self.assertAlmostEqual(gap(even=1, hold=1), 1, delta=0.02)
        self.assertAlmostEqual(gap(even=1, hold=0), 5, delta=0.1)

    def test_small_tsu_stays_silent(self):
        q = query("pau28", "k4", "a12", "cl10", "t4", "a12", "pau28")
        q.f0[44:54] = [0.0] * 10
        delivery()[1](q, [(28, "", None), (16, "か", 69), (10, "っ", 69), (16, "た", 69), (28, "", None)])
        self.assertEqual(q.f0[46:52], [0.0] * 6)
        self.assertTrue(np.isfinite(q.f0).all() and np.isfinite(q.volume).all())

    def test_version_names_the_manner(self):
        self.assertEqual(delivery()[0], delivery(vib=0.25)[0])
        self.assertEqual(delivery(vib=1)[0], delivery(vib=np.float64(1))[0])
        self.assertNotEqual(delivery()[0], delivery(vib=0.2)[0])
        with self.assertRaisesRegex(TypeError, "vibrato"):
            delivery(vibrato=1)


class Engine:
    """A teacher that gives every mora a consonant of four frames, and a singer that says nothing"""

    def __init__(self):
        self.takes = 0

    def create_sing_frame_audio_query(self, score, style):
        names = [p for note in score.notes for p in ([f"r4", f"a{note.frame_length - 4}"] if note.lyric else [f"pau{note.frame_length}"])]
        return query(*names)

    def frame_synthesis(self, q, style):
        self.takes += 1
        file = io.BytesIO()
        sf.write(file, np.zeros(round(len(q.f0) * 24000 / FPS)), 24000, format="WAV")
        return file.getvalue()


@unittest.skipUnless(importlib.util.find_spec("voicevox_core"), "needs the voicevox_core package")
class TakeTests(unittest.TestCase):
    def test_one_take_for_each_manner(self):
        engine, notes = Engine(), [(0.5, 1, 69, "ら", 80, "<"), (1, 2, 72, "ら", 80, ">")]
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(voicevox, "CACHE", Path(folder)), \
                mock.patch.object(voicevox, "_engine", lambda: engine):
            for style, takes in (({}, 1), ({}, 1), (dict(vib=0.1), 2), ({}, 2)):
                voicevox.sing(notes, 3 * voicevox.SR, "四国めたん", delivery(**style))
                self.assertEqual(engine.takes, takes)
            voicevox.sing(notes, 3 * voicevox.SR, "四国めたん", lambda start: delivery(vib=0.1 if start < 1 else 0.2))
            self.assertEqual(engine.takes, 2)


if __name__ == "__main__":
    unittest.main()
