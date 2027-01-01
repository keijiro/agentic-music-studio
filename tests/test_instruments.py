"""The ready-made instruments: what each of them promises, and that none breaks at the edges. Nothing here needs the SoundFont."""
import inspect
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest import mock

import numpy as np

from studio import instruments as ins
from studio import mix, synth, voicevox
from studio.score import Section
from studio.synth import PRE, SR, TAU, hz, spot

ALL = "saws pad glass chip pluck sub rubber kick snare clap snap hats riser impact".split()
DRUMS = "kick snare clap snap hats".split()


def play(f, text="A3:1 C4+E4+A4 E4:2", *, tempo=120, meter=4, bars=1, **kw):
    """-> the part and the sound of a few notes, with the given arguments of the part"""
    s = Section("demo", bars=bars, tempo=tempo, meter=meter, chart=" | ".join(["Am"] * bars))
    p = s.part("x", (0, 81), **{"human": (0, 0), "accent": 0, "gate": 1.0} | kw)
    p.mel(1, text)
    p.events()
    n = synth.length(p)
    if "stem" in inspect.signature(f).parameters:
        f = partial(f, stem=np.random.default_rng(1).normal(size=(n, 2)) * 0.01)
    return p, f(p, n)


def peak(x, t, seconds=0.4):
    """The strongest frequency of a stretch of sound"""
    y = x[spot(t):spot(t + seconds)].mean(axis=1)
    k = 2 ** 19
    return np.argmax(np.abs(np.fft.rfft(y * np.hanning(len(y)), k))) * SR / k


def cents(f, key):
    return 1200 * np.log2(f / hz(key))


class InstrumentTests(unittest.TestCase):
    def test_every_instrument(self):
        listed = {k for k, f in vars(ins).items() if inspect.isfunction(f) and f.__module__ == ins.__name__}
        self.assertEqual({k for k in listed if k[0] != "_"}, {*ALL, "sampler"})
        for name in ALL:
            with self.subTest(name):
                f = getattr(ins, name)
                p, x = play(f)
                self.assertEqual(x.shape, (synth.length(p), 2))
                self.assertTrue(np.isfinite(x).all())
                np.testing.assert_array_equal(x, play(f)[1])            # the same again
                self.assertGreater(synth.rms(x[spot(0):spot(0.5)]), 1e-3)
                if "stem" not in inspect.signature(f).parameters:
                    self.assertLess(np.abs(x[:spot(-0.03)]).max(), 1e-3)        # silent before the first beat, and at the end
                    self.assertLess(np.abs(x[-SR // 10:]).max(), 1e-3 * np.abs(x).max())

    def test_edges(self):
        """Very short, low, high and late notes, an odd meter, a tempo that changes, and a strum"""
        for name in ALL:
            with self.subTest(name):
                _, x = play(getattr(ins, name), "C1:1/8 C8:1/8 G9:1/4 A2+E3:1/4 r:1/4 C2+G8:2 | r:2 C4:1",
                            tempo=[(0, 70), (3, 170)], meter=3, bars=2, strum=12)
                self.assertTrue(np.isfinite(x).all())
                self.assertGreater(np.abs(x).max(), 1e-3)


class PitchTests(unittest.TestCase):
    def test_in_tune(self):
        for name, args in (("pad", dict(detune=0)), ("glass", {}), ("chip", dict(vibrato=0)), ("pluck", {}), ("sub", {}),
                           ("saws", dict(detune=0, wall=0, hiss=0, body=0))):
            with self.subTest(name):
                key = 45 if name == "sub" else 69
                _, x = play(partial(getattr(ins, name), **args), "A2:4" if name == "sub" else "A4:4")
                self.assertLess(abs(cents(peak(x, 0.5), key)), 6)

    def test_strummed_chord_has_one_low_square(self):
        """The square belongs below the lowest note, whether or not the keys are struck together"""
        bare, full = (play(partial(ins.saws, body=b, wall=0, hiss=0), "A3+C4+E4:4", strum=15)[1] for b in (0, 0.6))
        low = full - bare
        spectrum = np.abs(np.fft.rfft(low[spot(1):spot(1.5)].mean(axis=1) * np.hanning(SR // 2), 2 ** 19))
        at = lambda key: spectrum[round(float(hz(key)) * 2 ** 19 / SR) - 8:][:16].max()
        self.assertGreater(at(45), 20 * max(at(48), at(52)))        # A2, and neither C3 nor E3

    def test_sub_slides_only_into_held_notes(self):
        level = lambda x, t: synth.rms(x[spot(t) - 240:spot(t) + 240])
        _, apart = play(ins.sub, "A1:2 E2:2", gate=0.9)
        _, tied = play(ins.sub, "A1:2 E2:2", legato=True)
        self.assertLess(level(apart, 0.97), 0.05 * level(apart, 0.8))
        self.assertGreater(level(tied, 0.99), 0.3 * level(tied, 0.8))
        self.assertLess(abs(cents(peak(tied, 1.3), 40)), 10)

    def test_riser_climbs(self):
        up, down = (play(partial(ins.riser, down=d, tone=1.0), "C5:4")[1] for d in (False, True))
        bright = lambda x, t: peak(np.diff(x, axis=0), t, 0.2)
        self.assertGreater(bright(up, 1.7), 1.8 * bright(up, 0.3))
        self.assertLess(bright(down, 1.5), bright(down, 0.1))

    def test_impact_ends_on_its_tone(self):
        for tone in (34, 41):
            self.assertAlmostEqual(peak(play(partial(ins.impact, tone=tone), "C3:4")[1], 0.45, 0.8), tone, delta=1.5)


class DrumTests(unittest.TestCase):
    def test_key_does_not_matter(self):
        for name in set(DRUMS) - {"hats"}:
            a, b = (play(getattr(ins, name), text)[1] for text in ("C2:1 C2 r:2", "D5:1 A3 r:2"))
            np.testing.assert_array_equal(a, b)

    def test_hats_open_and_choke(self):
        late = lambda text: synth.rms(play(partial(ins.hats, sample=0), text)[1][spot(0.25):spot(0.33)])
        self.assertGreater(late("A#2:4"), 10 * late("F#2:4"))
        self.assertLess(late("A#2:1/4 F#2:1/4 r:3.5"), 0.3 * late("A#2:4"))

    def test_sample_is_heard_on_request(self):
        for name in ("snare", "hats"):
            f = getattr(ins, name)
            rest = lambda amount: np.abs(play(partial(f, sample=amount), "C2:1 r:3")[1][spot(1.5):spot(2.5)]).max()
            self.assertEqual(rest(0), 0)
            self.assertGreater(rest(0.5), 0)

    def test_velocity(self):
        for name in ("kick", "clap", "snap", "pluck", "glass", "impact"):
            f = getattr(ins, name)
            soft, loud = (np.abs(play(f, t)[1]).max() for t in ("C4:4?", "C4:4!"))
            self.assertGreater(loud, soft)


class Singer:
    """In the place of voicevox.sing: a tone at the written pitch that starts on the beat, behind a consonant of noise"""
    CONSONANTS = {"さ": 0.085, "か": 0.045, "あ": 0, "い": 0, "ア": 0}

    def __init__(self):
        self.calls = []

    def __call__(self, notes, n, singer, tune):
        (a, b, key, mora, _), = notes
        self.calls.append((mora, key, round(b - a, 2)))
        voicevox.used.add(singer)
        t, out = np.arange(n) / SR, np.zeros(n)
        vowel, noise = (t >= a) & (t < b), (t >= a - self.CONSONANTS[mora]) & (t < a)
        out[vowel] = 0.1 * np.sin(TAU * float(hz(key)) * (t[vowel] - a))
        out[noise] = 0.03 * np.random.default_rng(1).normal(size=noise.sum())
        return np.repeat(out[:, None], 2, axis=1)


class SamplerTests(unittest.TestCase):
    def setUp(self):
        self.sing = Singer()
        for name, value in (("sing", self.sing), ("available", lambda: True)):
            patch = mock.patch.object(voicevox, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        voicevox.used.clear()

    def play(self, words, text, *, part={}, **args):
        return play(partial(ins.sampler, words=words, **{"snap": 0, "wall": 0} | args), text, **part)[1]

    def morae(self, *args, **kw):
        self.play(*args, **kw)
        return [c[0] for c in self.sing.calls]

    def test_words_go_round(self):
        self.assertEqual(self.morae("さか", "A4:1 B4 C5 D5"), ["さ", "か", "さ", "か"])

    def test_one_mora_for_a_chord(self):
        self.assertEqual(self.morae("さか", "A4+C5+E5:2 B4:2", part=dict(strum=15)), ["さ", "さ", "さ", "か"])

    def test_long_marks_and_rests(self):
        self.assertEqual(self.morae("かーっ", "A4:1 B4 C5 D5"), ["か", "ア", "か"])
        x = self.play("かっ", "A4:1 B4 r:2")
        self.assertLess(synth.rms(x[spot(0.6):spot(0.9)]), 0.01 * synth.rms(x[spot(0.1):spot(0.4)]))

    def test_recorded_once(self):
        self.assertEqual(len(self.morae("あ", "A4:1 A4 A4 B4")), 2)

    def test_pitch(self):
        for text, mouth, sung, heard in (("A4:4", 0, 69, 69), ("A4:4", 2, 67, 69), ("A4:4", -3, 72, 69), ("C6:4", 0, 79, 84),
                                         ("C6:4", 7, 77, 84)):
            with self.subTest((text, mouth)):
                x = self.play("か", text, mouth=mouth)
                self.assertEqual(self.sing.calls[-1][1], sung)
                self.assertLess(abs(cents(peak(x, 0.5), heard)), 5)

    def test_vowel_is_on_the_beat(self):
        """However long the consonant is, which is heard before it, and however fast the mora is played"""
        for mora, seconds in self.sing.CONSONANTS.items():
            for mouth in (0, 5):
                with self.subTest((mora, mouth)):
                    x = self.play(mora, "r:1 A3:1 r:2", mouth=mouth, push=0)
                    tone = np.abs(np.convolve(x[:, 0], np.exp(-1j * TAU * 220 * np.arange(960) / SR), "same"))
                    half = np.argmax(tone > 0.5 * np.median(tone[spot(0.6):spot(0.8)])) / SR - PRE
                    self.assertAlmostEqual(half, 0.5, delta=0.006)
                    loud = np.argmax(np.abs(x[:, 0]) > 0.02 * np.abs(x).max()) / SR - PRE
                    self.assertAlmostEqual(loud, 0.5 - seconds / 2 ** (mouth / 12), delta=0.014)

    def test_long_notes_last(self):
        x = self.play("あ", "A4:12", part=dict(bars=3))
        self.assertGreater(synth.rms(x[spot(5.5):spot(5.9)]), 0.5 * synth.rms(x[spot(1):spot(2)]))

    def test_credit(self):
        p, _ = play(partial(ins.sampler, words="か"), "A4:4")
        p.synth = partial(ins.sampler, words="か")
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(synth, "CACHE", Path(folder)):
            for _ in range(2):                                      # played, and then read from the cache
                mix.mix_section(p.section, {"x": None})
                self.assertEqual(p.voices, ["春日部つむぎ"])
        self.assertEqual(len(self.sing.calls), 2)                   # once above, once in the first mix

    def test_mistakes(self):
        with self.assertRaisesRegex(ValueError, "no kana"):
            self.play("la la", "A4:4")
        with mock.patch.object(voicevox, "available", lambda: False), self.assertRaisesRegex(RuntimeError, "README"):
            self.play("か", "A4:4")


if __name__ == "__main__":
    unittest.main()
