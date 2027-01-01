"""Surge XT as an instrument. The sound is tested only where it is installed, see surge/setup.sh."""
import contextlib
import io
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

from studio import surge as module
from studio import synth
from studio.render import PRE, SR
from studio.score import Section
from studio.surge import BLOCK, STEP, available, find, play, schedule, surge
from studio.synth import hz, length, spot

SINE, SAW = "Templates/Init Sine", "Templates/Init Saw"
ROOT = Path(__file__).parents[1]


def part(text="A4:4", *, tempo=120, bars=1, **kw):
    s = Section("demo", bars=bars, tempo=tempo)
    p = s.part("x", (0, 80), **{"human": (0, 0), "accent": 0, "gate": 1.0} | kw).mel(1, text)
    p.events()
    return p


def sound(p, patch=SINE, **kw):
    return play(p, length(p), patch, **kw)


def key(y, t, seconds=0.3):
    """The key of the strongest frequency of a stretch of sound"""
    x, k = y[spot(t):spot(t + seconds)].mean(axis=1), 2 ** 19
    return 69 + 12 * np.log2(np.argmax(np.abs(np.fft.rfft(x * np.hanning(len(x)), k))) * SR / k / 440)


def level(y, t, seconds=0.2):
    return 20 * np.log10(synth.rms(y[spot(t):spot(t + seconds)]))


class ScheduleTests(unittest.TestCase):
    """What needs no Surge"""

    def test_notes(self):
        p = part("A4:1 r C5:2")
        start = round(PRE * SR / BLOCK)
        notes = [e for e in schedule(p, length(p), octave=1) if e[1] in ("on", "off")]
        self.assertEqual([e[1:3] for e in notes], [("on", 81), ("off", 81), ("on", 84), ("off", 84)])
        self.assertEqual(notes[0][0], start)
        self.assertLessEqual(abs(notes[2][0] - start - SR / BLOCK), 1)

    def test_a_struck_key_is_released_first(self):
        kinds = [e[1] for e in schedule(part("A4:2 A4"), SR * 8) if e[1] in ("on", "off")]
        self.assertEqual(kinds, ["on", "off", "on", "off"])

    def test_tempo(self):
        p = part(bars=2)
        self.assertEqual([e for e in schedule(p, length(p)) if e[1] == "tempo"], [(0, "tempo", 120.0, 0)])
        p = part(bars=2, tempo=[(0, 60), (8, 120)])
        ramp = [e for e in schedule(p, length(p)) if e[1] == "tempo"]
        self.assertGreater(len(ramp), 100)
        for block, _, bpm, _ in ramp[1:]:
            self.assertEqual(block % STEP, 0)
            self.assertAlmostEqual(bpm, p.section.bpm(p.section.beat(block * BLOCK / SR - PRE)), 3)

    def test_moves_and_controllers(self):
        p = part(expr=True, cc={1: 64, 11: 90})
        events = schedule(p, length(p), move={"a.filter1.cutoff": [(1, 0), (2, 12)]})
        moves = [e for e in events if e[1] == "move"]
        self.assertEqual(moves[0], (0, "move", "a.filter1.cutoff", 0.0))
        self.assertEqual(moves[-1][3], 12.0)
        self.assertEqual([e for e in events if e[1] == "cc"], [(0, "cc", 1, 64)])        # the volume is done afterwards
        self.assertEqual([e[0] for e in events], sorted(e[0] for e in events))

    def test_wrong_arguments_are_found_at_once(self):
        with self.assertRaises(TypeError):
            surge(SINE, cutoff=12)
        with self.assertRaisesRegex(ValueError, "no sends"):
            surge(SINE, fx="dry")
        with self.assertRaisesRegex(TypeError, "read_bytes"):
            play(part(), SR, Path("warm.fxp"))

    def test_a_score_can_be_read_without_surge(self):
        with mock.patch.object(module, "FOLDER", Path("/nowhere")):
            instrument = surge("Basses/No Such Patch")
            with self.assertRaisesRegex(RuntimeError, "requires Surge XT"):
                instrument(part(), SR)

    def test_key_follows_the_patch_of_the_song(self):
        with tempfile.TemporaryDirectory() as folder:
            file, keys = Path(folder) / "warm.fxp", []
            for content in (b"one", b"two", b"one"):
                file.write_bytes(content)
                keys.append(synth._key(part(synth=surge(file)), None))
        self.assertEqual(keys[0], keys[2])
        self.assertNotEqual(keys[0], keys[1])

    def test_setup_makes_the_version_that_is_expected(self):
        script = (ROOT / "surge/setup.sh").read_text()
        self.assertEqual(re.search(r"^VERSION=(\S+)", script, re.M)[1], module.VERSION)


@unittest.skipUnless(available(), "Surge XT is not installed")
class SoundTests(unittest.TestCase):
    def test_pitch_and_time(self):
        y = sound(part("A4:1 r C5:2"))
        self.assertAlmostEqual(key(y, 0.1), 69, 1)
        self.assertAlmostEqual(key(y, 1.2), 72, 1)
        loud = np.abs(y).max(axis=1) > 0.003
        self.assertLess(abs(np.argmax(loud) / SR - PRE), 0.002)
        self.assertAlmostEqual(key(sound(part(), octave=-1), 0.5), 57, 1)

    def test_bends(self):
        y = sound(part("A4:3> r:1", bendrange=12))
        self.assertAlmostEqual(key(y, 0.2), 69, 1)
        end = 1.5
        self.assertLess(key(y, end - 0.06, 0.05), 66.5)

    def test_the_same_in_every_run(self):
        p = part("A3+C4+E4:4")
        first, again, other = sound(p, SAW), sound(p, SAW), sound(p, SAW, seed=6)
        np.testing.assert_array_equal(first, again)
        self.assertGreater(np.abs(first - other).max(), 0.01)

    def test_expression_is_a_volume(self):
        y = sound(part("A4:4 | A4:4", bars=2, expr=True).mel(1, "r:8", dyn=(20, 120)))
        flat = sound(part("A4:4 | A4:4", bars=2))
        self.assertGreater(level(y, 3.5) - level(y, 0.3), 5)
        self.assertLess(abs(level(flat, 3.5) - level(flat, 0.3)), 1)

    def test_set_and_move(self):
        p, low = part("A2:4"), {"a.filter1.type": 1, "a.filter1.cutoff": -30}
        sos = signal.butter(4, 2000, "highpass", fs=SR, output="sos")
        bright = lambda y, t: level(signal.sosfilt(sos, y, axis=0), t) - level(y, t)
        closed = sound(p, SAW, set=low)
        opening = sound(p, SAW, set=low, move={"a.filter1.cutoff": [(0, -30), (4, 60)]})
        self.assertLess(bright(closed, 1.7), bright(sound(p, SAW), 1.7) - 20)
        self.assertLess(bright(opening, 0.1), bright(opening, 1.7) - 20)

    def test_modulation_follows_the_tempo(self):
        gate = dict(sync=["a.slfo1.rate"], set={"a.slfo1.shape": 2, "a.slfo1.rate": 1, "a.slfo1.trigmode": 0},
                    mod=[("slfo1", "a.volume", 0.9)])
        for tempo in (100, [(0, 80), (8, 160)]):
            p = part("C4:8", tempo=tempo, bars=2)
            s, y = p.section, sound(p, SAW, **gate)
            e = np.sqrt(uniform_filter1d((y ** 2).mean(axis=1), 240))[:spot(s.seconds)]
            middle = (e.max() + e.min()) / 2
            rises = s.beat(np.flatnonzero((e[1:] > middle) & (e[:-1] <= middle)) / SR - PRE)
            self.assertEqual(len(rises), 8)
            self.assertLess(np.abs(rises - np.round(rises)).max(), 0.02)

    def test_mistakes_are_explained(self):
        for text, kw in (("close to it: .*a.filter1.cutoff", dict(set={"a.filter1.cutof": 1})),
                         ("goes from -60 to 70", dict(set={"a.filter1.cutoff": 99})),
                         ("cannot modulate", dict(mod=[("lfo1", "a.polymode", 1)])),
                         ("cannot modulate", dict(mod=[("lfo9", "a.volume", 1)])),
                         ("cannot follow the tempo", dict(sync=["a.volume"]))):
            with self.assertRaisesRegex(RuntimeError, text):
                play(part(), SR, SAW, **kw)
        with self.assertRaisesRegex(ValueError, "Basses/Squared"):
            surge("Basses/Sqared")
        with self.assertRaisesRegex(RuntimeError, "a patch of the song"):
            play(part(), SR, b"this is no patch")

    def test_a_patch_of_the_song(self):
        p = part()
        np.testing.assert_array_equal(sound(p, find(SINE).read_bytes()), sound(p))

    def test_a_long_tail_is_faded_out(self):
        p = part()
        with contextlib.redirect_stdout(io.StringIO()) as log:
            y = sound(p, set={"a.aeg.r": 5})
        self.assertIn("demo/x: Surge still sounds", log.getvalue())
        self.assertLess(np.abs(y[-20:]).max(), 1e-4)

    def test_through_the_cache(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(synth, "CACHE", Path(folder)):
            p = part(synth=surge(SAW))
            self.assertFalse(p.sampled)
            first = synth.play(p)
            with mock.patch.object(module, "_run", side_effect=AssertionError("played again")):
                np.testing.assert_array_equal(synth.play(p), first)
        self.assertEqual(first.shape, (length(p), 2))

    def test_the_folders_of_the_user_stay_as_they_are(self):
        folders = [Path.home() / name for name in ("Music", "Documents", "Library/Application Support")]
        look = lambda: {f for folder in folders for f in folder.glob("Surge*")}
        before = look()
        sound(part())
        self.assertEqual(look(), before)


if __name__ == "__main__":
    unittest.main()
