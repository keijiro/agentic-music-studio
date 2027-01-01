"""Builds a tiny song in a separate project, the way an installed package is used."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import soundfile as sf

from studio.paths import SF2

SONG = '''NAME = "demo"
TITLE = "Demo"
ARTIST = "Test"
COMMENT = "Test"
LOUDNESS = -16
SECTIONS = ["track"]
'''
TRACK = '''from studio.score import Section


def make():
    s = Section("track", bars=2, tempo=120, chart="C | F")
    s.part("piano", (0, 0)).mel(1, "C5:1 E5 G5:2 | F5:2 C5")
    return s
'''


class BuildTests(unittest.TestCase):
    def test_build_in_another_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            song = root / "songs" / "demo"
            song.mkdir(parents=True)
            (root / "pyproject.toml").touch()
            (song / "song.py").write_text(SONG)
            (song / "track.py").write_text(TRACK)
            result = subprocess.run([sys.executable, "-m", "studio.build", "songs/demo"], cwd=root, text=True,
                                    capture_output=True, env=os.environ | {"STUDIO_HOME": str(SF2.parent.parent)})
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertRegex(result.stdout, r"0:00\.6  track  \| limiter mean \d")
            info = sf.info(root / "dist" / "demo.wav")
            self.assertEqual((info.samplerate, info.channels, info.subtype), (48000, 2, "PCM_24"))
            for name in ("dist/demo.mp3", "dist/demo.mid", "build/demo/overview.png", "build/demo/marks.json"):
                self.assertGreater((root / name).stat().st_size, 0, name)


if __name__ == "__main__":
    unittest.main()
