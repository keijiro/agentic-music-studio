"""What the report says about the tune, the voice and the limiter. Nothing here needs the SoundFont or VOICEVOX."""
import unittest
from unittest import mock

import numpy as np

from studio import listen, mix, voicevox
from studio.mix import PRE, SR, db
from studio.score import Section


class MelodyTests(unittest.TestCase):
    def section(self, text, lyric=None, lead=True, name="vocal", **kw):
        s = Section("demo", bars=4, tempo=120, chart="C | F | G | C", **kw)
        p = s.part(name, (1, 81))
        p.mel(1, text, lyric=lyric)
        p.mix["lead"] = lead
        return s

    def test_numbers(self):
        s = self.section("C4:1 E4 G4:1/2 A4 r:1 | F4:2 r | r:4 | r:4", "あいうえお")
        line, = listen.melody(s)                                # five beats of sound in sixteen, at two beats a second
        self.assertEqual(line, "tune     vocal: 5 notes, C4-A4, 2.0 a second, 31% of the time, 20% off the beat, 90% chord tones")

    def test_anticipation_belongs_to_the_next_chord(self):
        line, = listen.melody(self.section("r:3.5 A4:1/2 | _:3 r:1 | r:4 | r:4"))
        self.assertIn("100% chord tones", line)

    def test_blocks(self):
        s = self.section("C4:4 | r:4 | G4:2 B4 | C5:4", marks=[(1, "verse"), (2, "break"), (3, "chorus")])
        a, b = listen.melody(s)
        self.assertRegex(a, r"\[  1-  1\] verse vocal: 1 notes, C4-C4, .* 100% of the time")
        self.assertRegex(b, r"\[  3-  4\] chorus vocal: 3 notes, G4-C5, .* 100% of the time")

    def test_chords_of_a_lead(self):
        line, = listen.melody(self.section("C4+E4+G4:4 | r:4 | r:4 | r:4"))
        self.assertRegex(line, "1 notes, G4-G4, .* 25% of the time")

    def test_which_parts(self):
        s = self.section("C4:4", lead=False)
        self.assertEqual(listen.melody(s), [])                  # neither a lead nor a voice
        s.part("double", (1, 81)).mel(1, "C4:4", lyric="ら")
        self.assertEqual([line.split()[1] for line in listen.melody(s)], ["double:"])
        s.parts[0].mix["lead"] = True
        self.assertEqual([line.split()[1] for line in listen.melody(s)], ["vocal:"])

    def test_overlap(self):
        s = self.section("C4:2 E4", "あい")
        s.parts[0].mel(1, "G4:1", beat=3, lyric="う")
        self.assertEqual(listen.melody(s)[1:], ["!! bar   1.75  vocal: う begins 1.00 beats before い has ended"])
        s = self.section("C4:2 E4")                             # an instrument may do that
        s.parts[0].mel(1, "G4:1", beat=3)
        self.assertEqual(len(listen.melody(s)), 1)

    def test_no_chart(self):
        s = Section("demo", bars=1, tempo=120)
        s.part("vocal", (1, 81)).mel(1, "C4:4", lyric="ら")
        self.assertNotIn("chord", listen.melody(s)[0])


class LimiterTests(unittest.TestCase):
    def test_gain(self):
        t = np.arange(4 * SR) / SR
        x = np.sin(2 * np.pi * 200 * t)[:, None] * np.where((t > 1) & (t < 2), db(5), db(-6))[:, None] * [1, 1]
        gain = mix.limiter(x, -1)
        np.testing.assert_array_equal(mix.limit(x, -1), np.clip(x * gain[:, None], -db(-1), db(-1)))
        self.assertEqual(listen.reduction(gain[:SR // 2]), "mean 0.0  90% 0.0  99% 0.0  max 0.0 dB")
        self.assertRegex(listen.reduction(gain[round(1.2 * SR):round(1.8 * SR)]), r"mean 6\.0 .* max 6\.0 dB")
        self.assertEqual(listen.reduction(gain[:0]), "-")

    def test_master(self):
        x = np.random.default_rng(1).normal(size=(8 * SR, 2)) * 0.1
        y, gain = mix.master(x, -7, -1)
        self.assertEqual((y.shape, gain.shape), (x.shape, (len(x),)))
        self.assertAlmostEqual(mix.lufs(y[:5 * SR]), -7, delta=0.5)
        self.assertLess(gain.min(), 0.9)
        self.assertLessEqual(np.abs(y).max(), db(-1))


class SingerTests(unittest.TestCase):
    def test_pitch_is_measured_before_the_effects(self):
        """An effect that plays everything a fifth higher does not make the singer wrong"""
        def voice(notes, n, *_):
            x = np.zeros(n)
            for a, b, p, *_ in notes:
                i, j = round(a * SR), round(b * SR)
                x[i:j] = 0.1 * np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12 + (0.2 / 12 if p == 72 else 0)) * np.arange(j - i) / SR)
            return np.stack([x, x], axis=1)

        def fifth(x):
            t = np.arange(len(x))
            return np.stack([np.interp(t * 1.5 % len(x), t, c) for c in x.T], axis=1)

        s = Section("demo", bars=2, tempo=120)
        p = s.part("vocal", (1, 81), human=(0, 0), rev=0, fx=[fifth])
        p.mel(1, "A4:1 B4 C5 A4", lyric="らりるれ")
        p.mix["singer"] = "四国めたん"
        p.events()
        with mock.patch.object(voicevox, "available", lambda: True), mock.patch.object(voicevox, "sing", voice):
            out, solo, _ = mix.mix_section(s, {"vocal": None})
        self.assertEqual(p.sung.ndim, 1)
        cents = [c for *_, c in listen.intonation(p.sung, [(a + PRE, b + PRE, q, n.lyric) for a, b, q, _, n in p.played])]
        np.testing.assert_allclose(cents, [0, 0, 20, 0], atol=3)
        self.assertIn("4 notes measured, median error 0 cents, 0 beyond", listen.report(s, out, solo))


if __name__ == "__main__":
    unittest.main()
