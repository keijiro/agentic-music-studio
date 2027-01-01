"""Instruments written in Python: the hook in Part, the cache, and the building blocks. Nothing here needs the SoundFont."""
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import types
import unittest
from functools import lru_cache, partial
from pathlib import Path
from unittest import mock

import numpy as np
from scipy import signal

from studio import mix, render, synth, voicevox
from studio.score import Section
from studio.synth import PRE, SR, TAU, clock, line, moving, notes, panned, saturate, saw, spot, squash, stereo, sway, unison

TABLE = {"a": (1, 2)}


def deep():
    return TABLE["a"][0]


def helper():
    return deep() * np.ones((2, 2))[:, 0].max()


@lru_cache
def remembered():
    return 1


def blip(part, n, *, gain=1.0):
    return notes(part, n, lambda f, t, d, v, rng: panned(np.sin(TAU * f * t) * v * gain * helper() * remembered(), 0), 0.05)


def layered(part, n, *, stem):
    return stem * 0.5


def section(text="A4:1 C5 E5:2", tempo=120, **kw):
    s = Section("demo", bars=1, tempo=tempo, chart="Am")
    s.part("blip", (0, 48), **{"synth": blip, "human": (0, 0), "accent": 0} | kw).mel(1, text)
    s.parts[0].events()
    return s


def module(source):
    m = types.ModuleType("song_code")
    exec(compile(source, "song_code.py", "exec"), vars(m))
    return m


class CacheTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.plays = mock.Mock(wraps=synth.length)          # asked once whenever an instrument really plays
        for patch in (mock.patch.object(synth, "CACHE", Path(folder.name) / "synth"), mock.patch.object(synth, "length", self.plays)):
            patch.start()
            self.addCleanup(patch.stop)

    def key(self, **kw):
        return synth._key(section(**kw).parts[0], None)

    def test_plays_once(self):
        first, again = (synth.play(section().parts[0]) for _ in range(2))
        np.testing.assert_array_equal(first, again)
        self.assertEqual(self.plays.call_count, 1)
        self.assertEqual(len(list(synth.CACHE.iterdir())), 1)
        synth.play(section(text="A4:1 C5 F5:2").parts[0])
        self.assertEqual(self.plays.call_count, 2)

    def test_key_follows_the_music(self):
        keys = [self.key(), self.key(text="A4:1 C5 E5:1 r"), self.key(text="A4:1 C5> E5:2"), self.key(tempo=121),
                self.key(synth=partial(blip, gain=0.5)), self.key(synth=partial(blip, gain=0.6))]
        self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual(self.key(), keys[0])
        self.assertEqual(self.key(level=-20, rev=0.5, eq=[("hp", 100)]), keys[0])      # the mix is not part of the sound

    def test_key_follows_the_code(self):
        before = self.key()
        with mock.patch.dict(globals(), TABLE={"a": (1, 3)}):       # a table that is used two calls further down
            self.assertNotEqual(self.key(), before)
        with mock.patch.dict(globals(), deep=lambda: 2):
            self.assertNotEqual(self.key(), before)
        with mock.patch.dict(globals(), remembered=lru_cache(lambda: 2)):
            self.assertNotEqual(self.key(), before)
        self.assertEqual(self.key(), before)
        for a, b in ((slice(None), slice(1)), ({"x"}, {"y"}), (np.zeros(2), np.ones(2)), (1, 1.0)):
            self.assertNotEqual(synth._describe(a, set()), synth._describe(b, set()))

    def test_key_looks_into_modules_of_the_song(self):
        keys = set()
        for value in (1, 2):
            tools = module(f"LEVEL = {value}\ndef tone():\n    return LEVEL\n")
            song = module("def play(part, n):\n    return tools.tone()\n")
            song.tools = tools
            tools.__file__ = song.__file__ = "song_code.py"
            with mock.patch.dict(sys.modules, song_code=tools):
                keys.add(self.key(synth=song.play))
        self.assertEqual(len(keys), 2)

    def test_key_is_the_same_in_every_run(self):
        code = """
from studio import synth
from studio.score import Section
def play(part, n):
    return 1 if part.name in {"kick", "snare", "hats", "clap"} else 0
s = Section("demo", bars=1)
s.part("x", (0, 0), synth=play).mel(1, "C4:4")
s.parts[0].events()
print(synth._key(s.parts[0], None))"""
        runs = [subprocess.Popen([sys.executable, "-c", code], env=os.environ | {"PYTHONHASHSEED": seed}, stdout=subprocess.PIPE, text=True)
                for seed in "123"]
        keys = [run.communicate()[0] for run in runs]
        self.assertEqual(len(keys[0].strip()), 16)
        self.assertEqual(len(set(keys)), 1)

    def test_what_belongs_to_the_song(self):
        for v in (partial, os.path.join, np, np.zeros, np.random.default_rng, signal, signal.butter, mix.eq, voicevox.sing, Section, len):
            self.assertTrue(synth._foreign(v), v)
        for v in (helper, remembered, blip, type(self), sys.modules[__name__]):
            self.assertFalse(synth._foreign(v), v)

    def test_unknown_objects_are_never_cached(self):
        for _ in range(2):
            with contextlib.redirect_stdout(io.StringIO()) as log:
                synth.play(section(synth=partial(lambda part, n, thing: blip(part, n), thing=object())).parts[0])
            self.assertIn("demo/blip: its synth refers to an object (object)", log.getvalue())
        self.assertEqual(self.plays.call_count, 2)

    def test_singers_are_remembered(self):
        def choir(part, n):
            voicevox.used.add("雨晴はう")           # what voicevox.sing does
            return np.zeros((n, 2))
        for _ in range(2):
            voicevox.used.clear()
            voicevox.used.add("四国めたん")
            synth.play(section(synth=choir).parts[0])
            self.assertEqual(voicevox.used, {"四国めたん", "雨晴はう"})

    def test_wrong_output(self):
        for bad in (lambda part, n: np.zeros(n), lambda part, n: np.full((n, 2), np.nan)):
            with self.assertRaisesRegex(ValueError, "demo/blip"):
                synth.play(section(synth=bad).parts[0])


class HookTests(unittest.TestCase):
    def test_who_needs_a_stem(self):
        s = section()
        s.part("organ", (0, 17)).mel(1, "A4:4")
        s.part("both", (0, 48), synth=partial(layered)).mel(1, "A4:4")
        self.assertEqual([mix.needs_stem(p) for p in s.parts], [False, True, True])
        with mock.patch.object(render, "_stem_path", lambda p: f"{p.name}.wav"):
            self.assertEqual(render.render(s, mix.needs_stem), {"blip": None, "organ": "organ.wav", "both": "both.wav"})

    def test_singers_need_no_stem(self):
        s = Section("demo", bars=1)
        p = s.part("vocal", (1, 81)).mel(1, "A4:4", lyric="ら")
        p.mix["singer"] = "四国めたん"
        for installed in (True, False):
            with mock.patch.object(voicevox, "available", lambda: installed):
                self.assertEqual(mix.needs_stem(p), not installed)

    def test_slow_patches_do_not_pull_a_synth_forward(self):
        start = lambda **kw: section(**kw).parts[0].played[0][0]
        self.assertAlmostEqual(start(), 0)
        self.assertAlmostEqual(start(synth=None), -0.052)
        self.assertAlmostEqual(start(synth=layered), -0.052)

    def test_mixing(self):
        s = section(eq=[("hp", 2000), ("hp", 2000)])
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(synth, "CACHE", Path(folder)):
            out, solo, _ = mix.mix_section(s, render.render(s, mix.needs_stem))
            plain = synth.play(s.parts[0])
        self.assertTrue(np.isfinite(out).all())
        ratio = lambda x: np.abs(np.fft.rfft(x[:SR, 0]))[1000:].max() / np.abs(np.fft.rfft(x[:SR, 0]))[:1000].max()
        self.assertGreater(ratio(solo["blip"]), 3 * ratio(plain))       # the EQ comes after the instrument

    def test_synth_and_singer(self):
        s = section()
        s.parts[0].mix["singer"] = "四国めたん"
        with self.assertRaisesRegex(ValueError, "both a synth and a singer"):
            mix.mix_section(s, {"blip": None})


class BlockTests(unittest.TestCase):
    def peak(self, x, nfft=SR):
        return np.argmax(np.abs(np.fft.rfft(x[:nfft] * np.hanning(nfft))))

    def test_saw(self):
        f = 1234.0
        x = saw(np.full(SR, f))
        self.assertEqual(self.peak(x), 1234)
        spectrum = np.abs(np.fft.rfft(x * np.hanning(SR)))
        harmonic = np.zeros(len(spectrum), bool)
        for h in range(1, 20):
            harmonic[max(0, round(h * f) - 3):round(h * f) + 4] = True
        self.assertLess(20 * np.log10(spectrum[:5000][~harmonic[:5000]].max() / spectrum.max()), -50)      # no audible aliases

    def test_unison_is_wide_and_in_tune(self):
        x = unison(np.full(SR, 440.0), np.random.default_rng(1), 7, 0.17)
        self.assertEqual(x.shape, (SR, 2))
        self.assertAlmostEqual(self.peak(x.mean(axis=1)), 440, delta=5)
        self.assertLess(np.corrcoef(x.T)[0, 1], 0.8)

    def test_notes_start_on_time(self):
        p = section(text="r:1 A4:1 r:2").parts[0]
        x = notes(p, 3 * SR, lambda f, t, d, v, rng: panned(np.ones(len(t)), 0), 0.05)
        self.assertEqual(np.flatnonzero(x[:, 0])[0], spot(0.5))
        self.assertAlmostEqual(np.flatnonzero(x[:, 0])[-1] / SR, PRE + p.played[0][1] + 0.05, delta=0.002)

    def test_line(self):
        p = section(text="A3:1 A4:1 r:2", gate=1.0).parts[0]
        f, amp, age, vel = line(p, 2 * SR, glide=0.02)
        self.assertAlmostEqual(f[spot(0.4)], 220, delta=0.1)
        self.assertTrue(220 < f[spot(0.51)] < 440)
        self.assertAlmostEqual(f[spot(0.9)], 440, delta=0.1)
        self.assertAlmostEqual(age[spot(0.7)], 0.2, delta=0.001)
        self.assertEqual(amp[spot(1.2)], 0)
        self.assertAlmostEqual(vel[spot(0.2)], 0.8)

    def test_moving_filter(self):
        x = stereo(np.random.default_rng(1).normal(size=2 * SR))
        cutoff = np.where(np.arange(2 * SR) < SR, 500.0, 8000.0)
        y = moving(x, cutoff)
        level = lambda z, lo, hi: 10 * np.log10(np.mean(signal.sosfilt(signal.butter(4, [lo, hi], "bandpass", fs=SR, output="sos"), z[:, 0]) ** 2))
        for part, low in ((slice(0, SR), True), (slice(SR, None), False)):
            drop = level(y[part], 3000, 5000) - level(x[part], 3000, 5000)
            self.assertTrue(drop < -40 if low else drop > -3, drop)

    def test_shaping_any_level(self):
        t = clock(1)
        x = stereo(np.sin(TAU * 200 * t) * np.exp(-3 * t))
        for f in (partial(saturate, push=6), squash):
            loud, soft = f(x), f(x * 0.01)
            self.assertTrue(np.isfinite(loud).all())
            self.assertEqual(loud.shape, x.shape)
            fall = lambda y: synth.rms(y[SR // 10:SR // 5]) / synth.rms(y[-SR // 10:])
            self.assertLess(fall(loud), 0.8 * fall(x))                  # the tail has come up
            self.assertAlmostEqual(fall(loud), fall(soft), delta=0.05 * fall(loud))
        self.assertFalse(saturate(np.zeros((SR, 2)), 6).any())

    def test_automation_follows_the_tempo(self):
        s = Section("demo", bars=2, tempo=[(0, 60), (8, 120)])
        n = 8 * SR
        b = synth.beats(s, n)
        self.assertAlmostEqual(b[spot(s.time(3))], 3, delta=1e-3)
        gain = synth.along(s, n, [(2, 0), (4, 1)])
        self.assertAlmostEqual(gain[spot(s.time(4))], 1, delta=1e-3)
        self.assertEqual(gain[spot(s.time(1))], 0)
        g = sway(s, n, [(0, 4, 2, 0.8)])
        self.assertAlmostEqual(g[spot(s.time(0.11))], 1, delta=0.02)
        self.assertLess(g[spot(s.time(0.48))], 0.3)
        self.assertAlmostEqual(g[spot(s.time(6))], 1)


if __name__ == "__main__":
    unittest.main()
