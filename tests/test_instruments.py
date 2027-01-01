"""The ready-made instruments: what each of them promises, and that none breaks at the edges. Nothing here needs the SoundFont."""
import inspect
import unittest
from functools import partial

import numpy as np

from studio import instruments as ins
from studio import synth
from studio.score import Section
from studio.synth import PRE, SR, hz, spot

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
        self.assertEqual(listed, set(ALL))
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


if __name__ == "__main__":
    unittest.main()
