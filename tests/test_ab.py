"""Old against new: which places are compared, how they are matched, and which master is kept. Nothing here needs the SoundFont."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from studio import ab, build
from studio.mix import lufs
from studio.render import SR

MARKS = [[0.5, "verse"], [6.5, "chorus"], [12.5, "verse"], [18.5, "end"]]


def music(seconds, seed=1):
    """Noise whose colour changes slowly, so that no two places are alike"""
    rng, n = np.random.default_rng(seed), round(seconds * SR)
    t = np.arange(n) / SR
    low = np.repeat(np.cumsum(rng.normal(size=(n // 8 + 1, 2)), axis=0) * 0.0005, 8, axis=0)[:n]
    low -= np.repeat(low.reshape(-1, 2)[::SR // 20], SR // 20, axis=0)[:n]
    return 0.3 * low + 0.02 * rng.normal(size=(n, 2)) * (1 + 0.5 * np.sin(t))[:, None]


def at(x, t, seconds):
    return slice(round(t * SR), round((t + seconds) * SR))


class PlaceTests(unittest.TestCase):
    def setUp(self):
        self.old = music(24)
        self.sections = ab.sections(MARKS, 24)

    def test_sections(self):
        self.assertEqual(self.sections["verse", 1], (12.5, 18.5))
        self.assertEqual(self.sections["end", 0], (18.5, 24))

    def test_no_difference(self):
        for new in (self.old, self.old * 0.7):                  # a fader is no difference, the loudness is matched
            self.assertEqual(ab.places(self.old, new, self.sections, self.sections, 2, 5), [])

    def test_finds_the_change(self):
        new = self.old.copy()
        part = at(new, 14, 2)
        new[part, :] += 0.05 * np.sin(2 * np.pi * 3000 * np.arange(2 * SR) / SR)[:, None]
        (s, u, label, far), = ab.places(self.old, new, self.sections, self.sections, 2, 5)
        self.assertEqual((s, label), (u, "verse"))
        self.assertAlmostEqual(u, 14, delta=0.2)
        self.assertGreater(far, 0.3)

    def test_width_is_a_difference(self):
        new = self.old.copy()
        new[at(new, 6.5, 6)] = new[at(new, 6.5, 6)].mean(axis=1)[:, None]
        self.assertEqual([p[2] for p in ab.places(self.old, new, self.sections, self.sections, 2, 5)], ["chorus"])

    def test_song_that_grew(self):
        """Four seconds more in the first verse: what follows is compared with itself, and not with its neighbour"""
        new = np.concatenate([self.old[:round(5 * SR)], music(4, seed=2), self.old[round(5 * SR):]])
        later = ab.sections([[0.5, "verse"], [10.5, "chorus"], [16.5, "verse"], [22.5, "coda"]], 28)
        (s, u, label, _), = ab.places(self.old, new, self.sections, later, 1, 5)
        self.assertEqual(label, "verse")
        self.assertLess(u, 6)
        self.assertEqual(ab.find("chorus, 0:12", self.sections, later), [(6.5, 10.5, "chorus", None), (8.0, 12.0, "chorus", None)])
        for wrong, message in (("bridge", "no 'bridge'"), ("coda", "is new")):
            with self.assertRaisesRegex(SystemExit, message):
                ab.find(wrong, self.sections, later)

    def test_all_of_one_name(self):
        self.assertEqual([p[1] for p in ab.find("verse", self.sections, self.sections)], [0.5, 12.5])

    def test_same_loudness(self):
        a, b, louder = ab.pair(self.old, self.old * 2, 7, 7, 4)
        self.assertAlmostEqual(louder, 6, delta=0.05)
        self.assertAlmostEqual(lufs(a), lufs(b), delta=0.02)
        self.assertLessEqual(np.abs(b).max(), np.abs(self.old).max())           # nothing is turned up
        self.assertEqual((a[0].tolist(), b[-1].tolist()), ([0, 0], [0, 0]))
        a, b, _ = ab.pair(np.zeros((8 * SR, 2)), self.old, 1, 1, 4)              # silence is not matched
        self.assertGreater(lufs(b), lufs(self.old) - 2)


class KeepTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dist, self.out = (Path(folder.name) / k for k in ("dist", "build"))
        self.dist.mkdir(), self.out.mkdir()
        patch = mock.patch.object(build, "DIST", self.dist)
        patch.start()
        self.addCleanup(patch.stop)

    def build(self, sound):
        spare = build._set_aside("demo", self.out)
        for file, text in ((self.dist / "demo.wav", sound), (self.dist / "demo.mp3", "tags " + sound), (self.out / "marks.json", "marks " + sound)):
            file.write_text(text)
        build._keep(spare, "demo", self.out)
        kept = self.out / "previous"
        self.assertFalse((self.out / "previous.new").exists())
        return [(kept / f).read_text() for f in ("demo.wav", "demo.mp3", "marks.json")] if kept.exists() else None

    def test_keeps_the_last_different_master(self):
        self.assertIsNone(self.build("one"))
        self.assertIsNone(self.build("one"))
        self.assertEqual(self.build("two"), ["one", "tags one", "marks one"])
        self.assertEqual(self.build("two"), ["one", "tags one", "marks one"])
        self.assertEqual(self.build("three"), ["two", "tags two", "marks two"])

    def test_build_that_failed(self):
        self.build("one")
        build._set_aside("demo", self.out)
        self.assertEqual(self.build("two"), ["one", "tags one", "marks one"])


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs FFmpeg")
class CommandTests(unittest.TestCase):
    def test_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("songs/demo", "dist", "build/demo/previous"):
                (root / folder).mkdir(parents=True)
            (root / "pyproject.toml").touch()
            (root / "songs/demo/song.py").write_text('NAME, TITLE, ARTIST, COMMENT = "demo", "Demo", "Test", "By Test"\n')
            old = music(24)
            new = old.copy()
            new[at(new, 7, 3)] = new[at(new, 7, 3)][:, ::-1] * [1, 0.2]
            run = lambda *more: subprocess.run([sys.executable, "-m", "studio.ab", "songs/demo", *more], cwd=root, text=True, capture_output=True)
            self.assertIn("previous", run().stderr)                         # nothing to compare with yet
            for path, x, credit in (("build/demo/previous", old, "Voice: Old"), ("dist", new, "Voice: New")):
                sf.write(root / path / "demo.wav", x, SR, subtype="PCM_24")
                subprocess.run(["ffmpeg", "-loglevel", "error", "-i", root / path / "demo.wav", "-metadata", f"comment={credit}",
                                root / path / "demo.mp3"], check=True)
            for path in ("build/demo", "build/demo/previous"):
                (root / path / "marks.json").write_text(json.dumps(MARKS))
            result = run("--seconds", "2")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertRegex(result.stdout, r"A 0:00\.0  B 0:02\.2  chorus")
            self.assertAlmostEqual(sf.info(root / "build/demo/ab.wav").duration, 4.25, delta=0.01)
            self.assertEqual(ab._comment(root / "build/demo/ab.wav"), "Voice: New / A: Voice: Old")
            same = run("--before", "dist/demo.wav")
            self.assertIn("sound the same", same.stdout)


if __name__ == "__main__":
    unittest.main()
