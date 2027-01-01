"""The sung phrases, with a stand-in for the VOICEVOX engine: no model is needed."""
import importlib.util
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest import mock

import numpy as np
import soundfile as sf
from scipy import signal

from studio import build, mix, voicevox
from studio.score import Section

RATE = 24000


class Engine:
    """Answers every score with a flat A4 and a wave made of the tone that the real model leaves at half its sampling rate."""

    def __init__(self, wait=None):
        self.queries, self.scores, self.wait = [], [], wait

    def create_sing_frame_audio_query(self, score, style):
        self.scores.append(score.notes)
        n = sum(note.frame_length for note in score.notes)
        return SimpleNamespace(f0=[440.0] * n, volume=[1.0] * n, phonemes=[])

    def frame_synthesis(self, query, style):
        self.queries.append(query)
        if self.wait:
            self.wait.wait(5)
        n = round(len(query.f0) * RATE / voicevox.FPS)
        t = np.arange(n)
        file = io.BytesIO()
        sf.write(file, 0.1 * np.sin(2 * np.pi * 440 * t / RATE) + 0.1 * (-1.0) ** t, RATE, format="WAV", subtype="FLOAT")
        return file.getvalue()


@unittest.skipUnless(importlib.util.find_spec("voicevox_core"), "needs the voicevox_core package")
class VoiceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache = Path(folder.name) / "voice"
        self.engine = Engine()
        for patch in (mock.patch.object(voicevox, "CACHE", self.cache), mock.patch.object(voicevox, "_engine", lambda: self.engine),
                      mock.patch.object(voicevox, "available", lambda: True)):
            patch.start()
            self.addCleanup(patch.stop)
        voicevox.used.clear()

    def sing(self, *tags, tune=None):
        notes = [(0.5 + i, 1.5 + i, 69, "ら", 80, tag) for i, tag in enumerate(tags)]
        return voicevox.sing(notes, 4 * mix.SR, "四国めたん", tune)

    def semitones(self, query):
        """The pitch of the sung frames, without the PAD seconds of rest around them, relative to the first note."""
        pad = round(voicevox.PAD * voicevox.FPS)
        pitch = 12 * np.log2(np.array(query.f0)[pad:-pad])
        return pitch - pitch[10]

    def test_ornaments_bend_the_pitch(self):
        self.sing("", "<", ">")
        plain, scoop, fall = np.array_split(self.semitones(self.engine.queries[0]), 3)
        np.testing.assert_allclose(plain[:-2], 0, atol=1e-6)
        self.assertAlmostEqual(scoop.min(), -1.2, delta=0.1)
        np.testing.assert_allclose(scoop[len(scoop) // 2:-2], 0, atol=1e-6)
        np.testing.assert_allclose(fall[2:len(fall) // 2], 0, atol=1e-6)
        self.assertAlmostEqual(fall.min(), -3.9, delta=0.1)

    def test_mouth(self):
        """Sung lower and more slowly, heard at the same time: the A4 of the stand-in comes back higher."""
        notes = [(0.5, 1.5, 69, "ら", 80, ""), (1.5, 2.5, 72, "ら", 80, "")]
        for mouth, faster in ((0, 1), (12, 2), (2, 2 ** (2 / 12)), (-3, 2 ** (-3 / 12))):
            x = voicevox.sing(notes, 4 * mix.SR, "雨晴はう", None, mouth)[:, 0]
            sung = [n for n in self.engine.scores[-1] if n.lyric]
            self.assertEqual([n.key for n in sung], [69 - mouth, 72 - mouth])
            self.assertAlmostEqual(sum(n.frame_length for n in sung), 2 * voicevox.FPS * faster, delta=1.5)
            heard = np.flatnonzero(np.abs(x) > 0.01) / mix.SR
            self.assertAlmostEqual(heard[0], 0.5 - voicevox.PAD, delta=0.02)
            self.assertAlmostEqual(heard[-1], 2.5 + voicevox.PAD, delta=0.03)
            spectrum = np.abs(np.fft.rfft(x[mix.SR:2 * mix.SR] * np.hanning(mix.SR), 2 ** 19))
            cents = 1200 * np.log2(np.argmax(spectrum) * mix.SR / 2 ** 19 / 440 / faster)
            self.assertLess(abs(cents), 3)
        self.assertEqual(len(list(self.cache.iterdir())), 4)
        voicevox.sing(notes, 4 * mix.SR, "雨晴はう")             # no mouth is the same take as 0
        self.assertEqual(len(list(self.cache.iterdir())), 4)
        with self.assertRaisesRegex(ValueError, "whole"):
            voicevox.sing(notes, 4 * mix.SR, "雨晴はう", None, 1.5)

    def test_ornaments_survive_a_tune(self):
        def flatten(query, score):
            query.f0 = [440.0] * len(query.f0)
        self.sing(">", tune=("flat", flatten))
        self.assertLess(min(self.engine.queries[0].f0), 440 * 2 ** (-3.5 / 12))

    def test_plain_phrases_keep_their_take(self):
        # The key of a phrase without ornaments must not change, or every song loses the takes it was approved with.
        seen = []
        with mock.patch.object(voicevox.hashlib, "sha256", side_effect=lambda b: seen.append(b.decode()) or mock.DEFAULT) as sha:
            sha.return_value.hexdigest.return_value = "0" * 64
            self.sing("")
            self.sing("!")
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(seen[0], repr((voicevox.VERSION, [(28, "", None), (94, "ら", 69), (28, "", None)],
                                        [0.8, 0.8, 0.8], 3002, -4)))

    def test_same_phrase_in_parallel(self):
        self.engine = Engine(Barrier(4))            # all four have sung before the first one writes
        with ThreadPoolExecutor(4) as ex:
            takes = list(ex.map(lambda _: self.sing(""), range(4)))
        self.assertEqual(len(self.engine.queries), 4)
        for take in takes:
            np.testing.assert_array_equal(take, takes[0])
        self.assertEqual([p.suffix for p in self.cache.iterdir()], [".wav"])

    def test_carrier_is_removed(self):
        x = self.sing("")[:, 0]
        f, p = signal.welch(x[round(0.6 * mix.SR):round(1.4 * mix.SR)], mix.SR, nperseg=8192)
        level = lambda hz: 10 * np.log10(p[np.abs(f - hz) < 30].max() + 1e-20)
        self.assertLess(level(12000) - level(440), -60)
        self.assertAlmostEqual(np.abs(x[mix.SR:mix.SR + 4800]).max(), 0.1, delta=0.002)      # the voice itself is untouched

    def section(self):
        s = Section("demo", bars=2, tempo=120)
        lead = s.part("vocal", (1, 81), human=(0, 0))
        lead.mel(1, "A4:1 A4! A4? A4", lyric="ららら ら", vel=80)
        lead.mix.update(singer="四国めたん（ヒソヒソ）", vocal=True)
        chop = s.part("chop", (0, 80), fx=[lambda x: voicevox.sing([(0.5, 1, 69, "ら", 80)], len(x), "雨晴はう")])
        chop.mel(1, "A4:4")
        s.part("piano", (0, 0)).mel(1, "A4:4")
        for p in s.parts:
            p.events()
        return s

    def mixed(self):
        s = self.section()
        noise = np.random.default_rng(1).normal(size=(6 * mix.SR, 2)) * 0.1
        with mock.patch.object(mix, "read_stem", lambda path: noise.copy()):
            mix.mix_section(s, {p.name: None for p in s.parts})
        return s

    def test_accents_reach_the_singer(self):
        self.mixed()
        query = next(q for q in self.engine.queries if len(q.f0) > 200)
        pad = round(voicevox.PAD * voicevox.FPS)
        levels = [np.median(v) for v in np.array_split(np.array(query.volume)[pad:-pad], 4)]
        np.testing.assert_allclose(levels, [0.80, 0.94, 0.50, 0.80], atol=0.001)

    def test_credits(self):
        s = self.mixed()
        self.assertEqual({p.name: p.voices for p in s.parts}, {"vocal": ["四国めたん"], "chop": ["雨晴はう"], "piano": []})
        path = self.cache.parent / "demo.voices.json"
        build._note_voices(s, path)
        s.parts[1].voices = []                      # a song that keeps its chops in a cache of its own
        build._note_voices(s, path)
        parts = list(json.loads(path.read_text()).values())
        song = SimpleNamespace(COMMENT="Test", VOCAL="VOICEVOX:四国めたん")
        self.assertEqual(build.comment(song, parts), "Test / Vocal: VOICEVOX:四国めたん / Voices: VOICEVOX:雨晴はう")
        self.assertEqual(build.comment(song, parts, offvocal=True), "Test / Voices: VOICEVOX:雨晴はう")
        song.COMMENT = "Test / Voice samples: VOICEVOX:雨晴はう"
        self.assertEqual(build.comment(song, parts, offvocal=True), song.COMMENT)
        self.assertEqual(build.comment(SimpleNamespace(COMMENT="Test"), []), "Test")


if __name__ == "__main__":
    unittest.main()
