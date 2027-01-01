"""The pump for the kick, the hole for the lead, fades, full stops and the effects for voices. Nothing here needs the SoundFont."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy import signal

from studio import listen, mix, render, synth, voicevox
from studio.mix import PRE, SR, db, hole, lufs, pump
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


def steady(part, n):
    """The same tone as long as a note of the part lasts, with a release that rings for three seconds"""
    out = np.zeros((n, 2))
    for a, b, *_ in part.played:
        t = np.arange(round((b - a + 3) * SR)) / SR
        synth.put(out, synth.stereo(0.1 * np.sin(2 * np.pi * 500 * t) * np.exp(-np.maximum(0, t - (b - a)))), synth.spot(a))
    return out


class DeskTests(unittest.TestCase):
    """Two beats a second"""
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        patch = mock.patch.object(synth, "CACHE", Path(folder.name))
        patch.start()
        self.addCleanup(patch.stop)
        self.s = Section("demo", bars=4, tempo=120, space="hall")

    def pad(self, text, name="pad", **kw):
        return self.s.part(name, (0, 89), **dict(human=(0, 0), accent=0, rev=0, gate=1, synth=steady) | kw).mel(1, text)

    def mixed(self):
        for p in self.s.parts:
            p.events()
        out, solo, _ = mix.mix_section(self.s, {p.name: None for p in self.s.parts if p.heard()})
        self.out = out
        return solo

    def level(self, x, a, z):
        x = x[synth.spot(self.s.time(a)):synth.spot(self.s.time(z))]
        return 10 * np.log10(np.mean(x.astype(float) ** 2) + 1e-14)

    # ---- fades ---------------------------------------------------------------------------------------------
    def test_fade(self):
        self.pad("C4:16").fade((4, 0), (8, -12)).fade((12, 0), (12.1, -6))
        x = self.mixed()["pad"]
        ref = self.level(x, 2, 3)
        for a, want in ((3.5, 0), (5.9, -6), (9, -12), (14, -18)):
            self.assertAlmostEqual(self.level(x, a, a + 0.2) - ref, want, delta=0.3)

    def test_fade_leaves_the_matched_level_alone(self):
        """A curve in fx would be levelled out again"""
        self.pad("C4:16")
        self.pad("C4:16", "other").fade((0, -10))
        solo = self.mixed()
        self.assertAlmostEqual(lufs(solo["pad"]) - lufs(solo["other"]), 10, delta=0.05)

    def test_fade_reaches_the_reverb(self):
        self.pad("C4:16", rev=0.5).fade((4, 0), (4.1, -80))
        self.mixed()
        self.assertLess(self.level(self.out, 15, 16), self.level(self.out, 2, 3) - 50)

    def test_wrong_fades(self):
        for points in ((), ((4, 0), (4, -6)), ((4, 0), (2, -6))):
            with self.assertRaisesRegex(ValueError, "fade"):
                self.pad("C4:16").fade(*points)

    # ---- stops ---------------------------------------------------------------------------------------------
    def test_stop(self):
        self.pad("C4:16"), self.pad("E4:16", "choir")
        self.s.stop(6, 8, keep="choir")
        solo = self.mixed()
        self.assertEqual(np.abs(solo["pad"][synth.spot(3.001):synth.spot(3.99)]).max(), 0)
        self.assertAlmostEqual(self.level(solo["pad"], 4, 5.9), self.level(solo["pad"], 8.1, 10), delta=0.1)       # it is held through
        self.assertAlmostEqual(self.level(solo["choir"], 4, 5.9), self.level(solo["choir"], 6.1, 7.9), delta=0.1)

    def test_no_clicks(self):
        self.pad("C4:16")
        self.s.stop(6, 8)
        self.s.parts[0].events()
        g = mix.stopped(self.s.parts[0], 12 * SR)
        self.assertLess(np.abs(np.diff(g)).max(), 0.006)
        self.assertEqual([g[synth.spot(t)] for t in (2.99, 3, 3.99, 4)], [1, 0, 0, 1])

    def test_nothing_comes_back_after_a_stop(self):
        """The release of the note before the stop is as long as the stop and more"""
        self.pad("C4:6 r:4 C4:6")
        self.pad("C4:6 r:10", "last")
        self.s.stop(6, 8)
        solo = self.mixed()
        self.assertEqual(np.abs(solo["pad"][synth.spot(3.001):synth.spot(4.98)]).max(), 0)
        self.assertGreater(self.level(solo["pad"], 10, 11), -40)
        self.assertEqual(np.abs(solo["last"][synth.spot(3.001):]).max(), 0)

    def test_early_attack_survives(self):
        """The player comes 20 ms before the beat on which the stop ends"""
        p = self.pad("C4:6 r:2 C4:8", push=-20)
        self.s.stop(6, 8)
        self.assertGreater(self.level(self.mixed()["pad"], 7.965, 8), -40)
        self.assertAlmostEqual(p.played[1][0], 3.98)

    def test_consonant_after_a_stop(self):
        """A voice begins before its note, even if that is in the stop"""
        def voice(notes, n, *_):
            x = np.zeros((n, 2))
            for a, b, *_ in notes:
                x[round((a - 0.12) * SR):round(b * SR)] = 0.1
            return x
        p = self.pad("C4:6 r:2 C4:8", "vocal", synth=None)
        for n in p.notes:
            n.lyric = "さ"
        p.mix["singer"] = "四国めたん"
        self.s.stop(6, 8)
        with mock.patch.object(voicevox, "available", lambda: True), mock.patch.object(voicevox, "sing", voice):
            x = self.mixed()["vocal"]
        start = p.played[1][0]
        self.assertAlmostEqual(self.level(x, 2 * start - 0.22, 2 * start - 0.02), self.level(x, 9, 10), delta=0.1)
        self.assertEqual(np.abs(x[synth.spot(3.001):synth.spot(start - 0.157)]).max(), 0)

    def test_notes_of_a_stop(self):
        p = self.pad("C4:4 D4 E4:1 F4 G4:2 A4:4")
        self.s.stop(6, 9)
        self.assertEqual([(n.t, n.d) for n in p.heard()], [(0, 4), (4, 2), (9, 1), (10, 2), (12, 4)])
        self.assertEqual([(n.t, n.d) for n in p.notes][1], (4, 4))               # the score itself is left alone
        p.events()
        self.assertEqual(len(p.played), 5)
        self.assertEqual(listen.melody(self.s), [])
        p.mix["lead"] = True
        self.assertIn("5 notes", listen.melody(self.s)[0])

    def test_part_that_is_silent_altogether(self):
        self.pad("C4:16"), self.pad("r:6 C4:2", "hit")
        self.s.stop(6, 8)
        self.assertEqual(list(render.render(self.s, lambda p: False)), ["pad"])
        self.assertEqual(list(self.mixed()), ["pad"])

    def test_swing(self):
        """A stop on an off-beat begins where the players put that off-beat"""
        self.s.swing = 0.66
        self.pad("C4:16"), self.pad("C4:16", "straight", swing=False)
        self.s.stop(6.5, 8)
        solo = self.mixed()
        for name, a in (("pad", 3.33), ("straight", 3.25)):
            x = np.abs(solo[name][:, 0])
            self.assertGreater(x[synth.spot(a - 0.02):synth.spot(a - 0.006)].max(), 0.001)
            self.assertEqual(x[synth.spot(a + 0.001):synth.spot(3.9)].max(), 0)

    def test_kick_in_a_stop_does_not_pump(self):
        self.pad("C4:16", pump=(0.5, 0.5)), self.pad("r:6 C2:1/2 r:9.5", "kick")
        self.s.stop(6, 7, keep="pad")
        x = self.mixed()["pad"]
        self.assertAlmostEqual(self.level(x, 6, 6.2), self.level(x, 4, 5), delta=0.1)

    def test_wrong_stop(self):
        with self.assertRaisesRegex(ValueError, "stop"):
            self.s.stop(8, 6)


class VoiceTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(4 * SR) / SR
        self.tone = lambda f, a=0.1: a * np.sin(2 * np.pi * f * self.t)
        self.part = lambda x, f: abs(np.mean(x[SR:3 * SR].mean(axis=1) * np.exp(-2j * np.pi * f * self.t[SR:3 * SR]))) * 2

    def test_tame(self):
        calm = synth.stereo(self.tone(300) + self.tone(3000, 0.01) + self.tone(7000, 0.01))
        np.testing.assert_allclose(mix.tame(calm)[SR:-SR], calm[SR:-SR], atol=1e-6)             # nothing dominates
        for f in (3000, 7500):
            harsh = synth.stereo(self.tone(300, 0.05) + self.tone(f))
            y = mix.tame(harsh)
            self.assertLess(self.part(y, f), 0.08)
            self.assertAlmostEqual(self.part(y, 300), 0.05, delta=0.001)

    def test_tame_keeps_the_sides(self):
        x = np.stack([self.tone(300) + self.tone(3000), self.tone(300)], axis=1)
        y = mix.tame(x)
        self.assertGreater(np.abs(y[:, 0] - y[:, 1]).max(), 0.05)
        self.assertLess(np.abs(y[SR:-SR, 1] - x[SR:-SR, 1]).max(), 0.001)

    def test_sparkle(self):
        x = synth.stereo(self.tone(300) + self.tone(5000, 0.02))
        y = mix.sparkle(x, 0.3)
        self.assertGreater(self.part(y, 15000), 1e-3)
        self.assertLess(self.part(x, 15000), 1e-6)
        self.assertAlmostEqual(self.part(y, 300) / self.part(x, 300), 1, delta=0.01)
        self.assertEqual(np.abs(mix.sparkle(np.zeros((SR, 2)), 0.3)).max(), 0)

    def test_double(self):
        x = synth.stereo(self.tone(1000))
        wet = mix.spread(x)
        self.assertGreater(np.abs(wet[SR:, 0] - wet[SR:, 1]).max(), 0.05)
        self.assertEqual(np.abs(wet[:round(0.009 * SR)]).max(), 0)                               # it comes after the voice
        y = mix.double(x, 0.3)
        self.assertAlmostEqual(np.abs(y - x)[SR:].max(), 0.03, delta=0.004)


if __name__ == "__main__":
    unittest.main()
