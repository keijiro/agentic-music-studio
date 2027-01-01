"""The two ways in which the mixer makes room: the pump for the kick, and the hole for the lead. Nothing here needs the SoundFont."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy import signal

from studio import mix, synth
from studio.mix import PRE, SR, hole, pump
from studio.score import Section


def tone(part, n):
    """A steady chord of two tones, wide and as long as the stem"""
    t = np.arange(n) / SR
    return np.stack([np.sin(2 * np.pi * 1500 * t) + 0.5 * np.sin(2 * np.pi * 150 * t), np.sin(2 * np.pi * 1500 * t + 1)], axis=1) * 0.1


def click(part, n):
    return tone(part, n) * 1e-3


class PumpTests(unittest.TestCase):
    def setUp(self):
        self.section = Section("demo", bars=4, tempo=120)

    def test_shape(self):
        g = pump(self.section, 4 * SR, [1.0, 2.0], 0.8, 0.5)            # half a beat is 0.25 s
        at = lambda t: g[round(t * SR)]
        self.assertEqual([at(0.5), at(0.99), at(1.26), at(3)], [1, 1, 1, 1])
        self.assertAlmostEqual(at(1.0), 0.2)
        self.assertAlmostEqual(at(1.015), 0.2)
        self.assertTrue((np.diff(g[round(1.0 * SR):round(1.25 * SR)]) >= -1e-12).all())
        self.assertAlmostEqual(g.min(), 0.2)

    def test_no_clicks(self):
        g = pump(self.section, 4 * SR, [1.0, 1.1, 1.5, 2.0], 1.0, 0.5)
        self.assertLess(np.abs(np.diff(g)).max(), 0.006)                # from open to closed in 6 ms, and no faster

    def test_follows_the_tempo(self):
        s = Section("demo", bars=4, tempo=[(0, 60), (7.9, 60), (8, 180)])
        late = PRE + s.time(12)
        g = pump(s, 20 * SR, [PRE + 1, late], 0.5, 1)
        closed = lambda t: np.sum(g[round((t - 0.1) * SR):round((t + 1.5) * SR)] < 0.999) / SR
        self.assertAlmostEqual(closed(PRE + 1) / closed(late), 3, delta=0.1)

    def test_edges(self):
        self.assertEqual(len(pump(self.section, SR, [0.0, 0.001, 0.99, 5.0], 0.5, 1)), SR)
        np.testing.assert_array_equal(pump(self.section, SR, [], 0.5, 1), 1)
        for wrong in ((1.2, 1), (0.5, 0), (-0.1, 1)):
            with self.assertRaisesRegex(ValueError, "pump"):
                pump(self.section, SR, [0.5], *wrong)


class HoleTests(unittest.TestCase):
    def test_only_the_middle_of_the_centre(self):
        t = np.arange(4 * SR) / SR
        def left(low, mid):
            return 0.1 * np.sin(2 * np.pi * 120 * t) * low + 0.1 * np.sin(2 * np.pi * 1500 * t) * mid
        x = np.stack([left(1, 1) + 0.05 * np.sin(2 * np.pi * 2000 * t), left(1, 1) - 0.05 * np.sin(2 * np.pi * 2000 * t)], axis=1)
        y = hole(x, [(1.5, 2.5)], 0.4)
        np.testing.assert_allclose(y[:, 0] - y[:, 1], x[:, 0] - x[:, 1], atol=1e-12)
        np.testing.assert_allclose(y[:round(1.35 * SR)], x[:round(1.35 * SR)], atol=1e-12)
        np.testing.assert_allclose(y[round(2.7 * SR):], x[round(2.7 * SR):], atol=1e-12)
        level = lambda z, f: np.abs(np.mean(z[round(1.6 * SR):round(2.4 * SR)].mean(axis=1) * np.exp(-2j * np.pi * f * t[round(1.6 * SR):round(2.4 * SR)])))
        self.assertAlmostEqual(level(y, 1500) / level(x, 1500), 0.6, delta=0.01)
        self.assertAlmostEqual(level(y, 120) / level(x, 120), 1, delta=0.01)


class SectionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        patch = mock.patch.object(synth, "CACHE", Path(folder.name))
        patch.start()
        self.addCleanup(patch.stop)

    def levels(self, kick="", lead="", pulse=(), times=(), name="pad", **kw):
        """The level of the pad around the given beats, in relation to its usual one"""
        s = Section("demo", bars=4, tempo=120, pulse=pulse, chart="C | C | C | C")
        flat = dict(human=(0, 0), accent=0, rev=0, synth=click)
        pad = s.part(name, (0, 89), **flat | dict(synth=tone) | kw)
        pad.mel(1, "C4:16")
        for part, text in (("kick", kick), ("vocal", lead)):
            if text:
                s.part(part, (0, 1), **flat).mel(1, text)
        if lead:
            s.parts[-1].mix["lead"] = True
        for p in s.parts:
            p.events()
        solo = mix.mix_section(s, {p.name: None for p in s.parts})[1][name]
        mid = signal.sosfiltfilt(signal.butter(2, [1200, 1900], "bandpass", fs=SR, output="sos"), solo.sum(axis=1))
        env = np.sqrt(np.convolve(mid ** 2, np.ones(240) / 240, "same"))
        return [round(float(env[round((PRE + s.time(b) + 0.005) * SR)] / np.median(env[:8 * SR])), 2) for b in times]

    def test_kick_pumps(self):
        dips = self.levels("C2:4 | C2:2 C2:2? | r:4 | r:4", times=(0, 4, 6, 9), pump=(0.5, 0.5))
        for got, want in zip(dips, (0.5, 0.5, 1, 1)):                   # the ghost note does not count
            self.assertAlmostEqual(got, want, delta=0.03)

    def test_pulse_pumps_without_a_kick(self):
        for got, want in zip(self.levels(pulse=(2, 3.5), times=(0, 2, 3.5, 5), pump=(0.5, 0.5)), (1, 0.5, 0.5, 1)):
            self.assertAlmostEqual(got, want, delta=0.03)

    def test_hole_opens_for_the_lead(self):
        inside, outside = self.levels(lead="r:4 | C5:4 | r:4 | r:4", times=(6, 10), hole=0.5)
        self.assertAlmostEqual(inside / outside, 0.5, delta=0.05)
        self.assertEqual(self.levels(lead="r:4 | C5:4 | r:4 | r:4", times=(1, 6, 10)), [1, 1, 1])

    def test_lead_makes_no_room_for_itself(self):
        s = Section("demo", bars=4, tempo=120)
        p = s.part("vocal", (1, 81), synth=tone, human=(0, 0), hole=1.0)
        p.mel(1, "C5:16").events()
        p.mix["lead"] = True
        with mock.patch.object(mix, "hole", side_effect=AssertionError):
            mix.mix_section(s, {"vocal": None})

    def test_nothing_happens_unasked(self):
        self.assertEqual(self.levels("C2:4 | C2 | C2 | C2", "C5:4 | C5 | C5 | C5", pulse=range(16), times=(0, 4, 8)), [1, 1, 1])
        self.assertEqual(self.levels(times=(0, 4, 8), hole=0.5), [1, 1, 1])             # there is no lead


if __name__ == "__main__":
    unittest.main()
