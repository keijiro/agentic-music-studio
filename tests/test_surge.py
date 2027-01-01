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
from studio import surge_table, synth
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


def tone(key=0, n=SR, shape=lambda h: 1 / h):
    """A tone with overtones, key semitones above C4"""
    f = 261.6256 * 2 ** (key / 12)
    return sum(shape(h) * np.sin(2 * np.pi * f * h * np.arange(n) / SR) for h in range(1, int(16000 / f)))


def take(*stretches):
    """What measure() expects: stretches [(from second, samples), ...] of a mono sound in silence"""
    y = np.zeros((round(surge_table.END * SR), 2))
    for t, x in stretches:
        y[round(t * SR):round(t * SR) + len(x)] += x[:, None] * 0.1
    return y


class TableTests(unittest.TestCase):
    """Measuring sounds that are known, and searching. Needs no Surge"""

    def test_pitch(self):
        square = lambda h: h % 2 / h
        noise = np.random.default_rng(1).normal(size=SR)
        for x, expected in ((tone(), (0, None)), (tone(-24), (-24, None)), (tone(7), (7, None)), (tone() + 0.4 * noise, (0, None)),
                            (tone() + 0.25 * tone(-12, shape=square), (0, -12)), (tone() + tone(-12, shape=square), (-12, None)),
                            (tone() + 0.7 * tone(12), (0, None)), (tone(-12, shape=lambda h: 1 / h + (h in (12, 13))), (-12, None)),
                            (tone(-24) + 0.9 * tone(38, shape=lambda h: h == 1), (-24, None)),
                            (noise, (None, None)), (0 * noise, (None, None))):
            self.assertEqual(surge_table._pitch(x[:SR // 3]), expected)

    def test_envelope(self):
        x, t = tone(n=round(1.5 * SR)), np.arange(round(1.5 * SR)) / SR
        ring = tone(n=3 * SR) * 10 ** (-np.arange(3 * SR) / SR * 20 / 20)           # falls by 20 dB a second
        row = surge_table.measure(take((0.1, x * np.minimum(t / 0.4, 1)), (5.6, (0.5 * x * np.minimum(t / 0.4, 1))[:SR // 3])))
        self.assertAlmostEqual(row["attack"], 200, delta=10)
        self.assertEqual((row["held"], row["tail"], row["width"], row["touch"], row["plays"]), (0, 0, 0, 6, ""))
        row = surge_table.measure(take((0.1, ring), (5.6, x[:SR // 3])))
        self.assertAlmostEqual(row["held"], -26, delta=1)
        self.assertAlmostEqual(row["tail"], 0.5, delta=0.05)
        self.assertLess(row["attack"], 5)
        self.assertEqual(surge_table.measure(take()), {})

    def test_what_moves_by_itself(self):
        plays = lambda x: surge_table.measure(take((0.1, x)))["plays"]
        t = np.arange(round(1.5 * SR)) / SR
        keys = (0, 3, 7, 10, 5, 2)
        self.assertEqual(plays(np.concatenate([tone(k, SR // 4) for k in keys])), "sequence")
        self.assertEqual(plays(tone(n=len(t)) * (t % 0.25 < 0.12)), "pulse")
        overtones = sum(np.sin(2 * np.pi * 261.6256 * h * t) / h * (1 + 8 * (np.floor(t * 8) % 5 + 2 == h)) for h in range(1, 20))
        self.assertEqual(plays(overtones), "")                                      # one comes forward after the other

    def test_facts_of_a_file(self):
        file = lambda wave: (f'<meta name="x" category="y" comment="A &amp; B" author="N" /><scenemode type="0" value="0" />'
                             f'<scene_active type="0" value="0" /><a_polymode type="0" value="1" />'
                             f'<a_osc1_type type="0" value="11" /><a_osc1_param0 type="0" value="{wave}" />').encode()
        self.assertEqual(surge_table._facts(file(4)), dict(author="N", comment="A & B", voices="mono", repeats=False))
        self.assertTrue(surge_table._facts(file(0))["repeats"])

    def test_search(self):
        row = dict(pitch=0.0, sub=None, attack=5, held=0, tail=0.1, bright=500, width=0, touch=3, voices="poly", plays="",
                   author="Ann", comment="", repeats=True)
        rows = {"Basses/One": row | dict(pitch=-12.1, bright=900, voices="mono"), "Basses/Two": row | dict(pitch=-11.9, attack=80),
                "Leads/Three": row | dict(comment="Like a bass", plays="pulse"),
                "Basses/Mute": dict(author="", comment="", repeats=True)}
        names = lambda *words: [name for name, _ in surge_table.search(rows, words)]
        self.assertEqual(names("bass"), ["Basses/One", "Basses/Two", "Leads/Three"])
        self.assertEqual(names("bass", "pitch=-12", "sort=bright"), ["Basses/Two", "Basses/One"])
        self.assertEqual(names("ann", "sort=-attack"), ["Basses/Two", "Basses/One", "Leads/Three"])
        self.assertEqual(names("attack=..10", "voices=mono"), ["Basses/One"])
        self.assertEqual((names("attack=50.."), names("plays=no", "three")), (["Basses/Two"], []))
        self.assertEqual(names("sub=-12"), [])
        for word, message in (("speed=1", "no column"), ("sort=speed", "no column"), ("attack=fast", "a range")):
            with self.assertRaisesRegex(ValueError, message):
                names(word)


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
            with mock.patch.object(module, "run", side_effect=AssertionError("played again")):
                np.testing.assert_array_equal(synth.play(p), first)
        self.assertEqual(first.shape, (length(p), 2))

    def test_the_folders_of_the_user_stay_as_they_are(self):
        folders = [Path.home() / name for name in ("Music", "Documents", "Library/Application Support")]
        look = lambda: {f for folder in folders for f in folder.glob("Surge*")}
        before = look()
        sound(part())
        self.assertEqual(look(), before)

    def test_a_table_is_measured_once(self):
        names = ["Basses/Squared", "Plucks/Saw Pluck", "Templates/Audio In Mono Osc 1"]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(module, "FOLDER", Path(tmp)), \
                mock.patch.object(module, "patches", return_value=dict.fromkeys(names)), contextlib.redirect_stderr(io.StringIO()):
            rows = surge_table.table()
            self.assertEqual([p.name for p in Path(tmp).iterdir()], [f"measured-{surge_table.TAKE}.json"])
            with mock.patch.object(surge_table, "ProcessPoolExecutor", side_effect=AssertionError):
                self.assertEqual(surge_table.table(), rows)
        self.assertEqual([name for name, _ in surge_table.search(rows, [])], names[:2])
        self.assertEqual((rows[names[0]]["pitch"], rows[names[0]]["voices"], rows[names[0]]["author"]), (-12, "mono", "Claes"))
        self.assertGreater(rows[names[0]]["held"], -6)


if __name__ == "__main__":
    unittest.main()
