"""Which cached files are still needed. Nothing here needs the SoundFont."""
import contextlib
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from studio import prune, render, synth, voicevox
from studio.score import Section

A, B = "0123456789abcdef", "fedcba9876543210"


def beep(part, n):
    return np.zeros((n, 2))


def make():
    s = Section("track", bars=1, tempo=120)
    s.part("piano", (0, 0)).mel(1, "C4:4")
    s.part("lead", (0, 80), synth=beep).mel(1, "C4:4")
    s.part("silent", (0, 0))
    s.part("vocal", (1, 81)).mel(1, "C4:4", lyric="ら")
    s.parts[-1].mix["singer"] = "四国めたん"
    return s


class PruneTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        module = types.ModuleType("prune_demo")
        module.make = make
        for patch in (mock.patch.object(render, "CACHE", self.root / "stems"), mock.patch.object(synth, "CACHE", self.root / "synth"),
                      mock.patch.object(render, "_engine_key", lambda font: b"engine"), mock.patch.object(voicevox, "available", lambda: True),
                      mock.patch.dict(sys.modules, prune_demo=module)):
            patch.start()
            self.addCleanup(patch.stop)
        for d in ("stems", "synth", "voice"):
            (self.root / d).mkdir()

    def file(self, name, voices=None):
        path = self.root / name
        if path.suffix == ".npz":
            np.savez(path, y=np.zeros((4, 2)), **({} if voices is None else dict(voices=np.array(voices, dtype=str))))
        else:
            path.write_bytes(b"x" * 1000)
        return path

    def run_main(self, files, *args):
        out = io.StringIO()
        with (mock.patch.object(prune, "songs", lambda: ["songs.demo"]), mock.patch.object(prune, "needed", lambda p: files),
              mock.patch.object(sys, "argv", ["prune", *args]), contextlib.redirect_stdout(out)):
            try:
                prune.main()
            except SystemExit as e:
                out.write(str(e))
        return out.getvalue()

    def test_needed(self):
        """The patch of a part that a synth or a singer plays is not rendered, and a part without notes has no file"""
        files = prune._section("prune_demo")
        self.assertEqual(sorted(f"{f.parent.name}/{f.name.rsplit('.', 2)[0]}{f.suffix}" for f in files), ["stems/track.piano.wav", "synth/track.lead.npz"])
        s = make()
        for p in s.parts[:2]:
            p.events()
        self.assertEqual(files, {render.stem_file(s.parts[0]), synth.sound_file(s.parts[1])})

    def test_names_are_those_that_are_written(self):
        part = make().parts[1]
        part.events()
        synth.play(part)
        self.assertEqual(list((self.root / "synth").iterdir()), [synth.sound_file(part)])

    def test_sort(self):
        used = self.file(f"stems/track.piano.{A}.wav")
        self.file(f"stems/track.piano.{A}.mid")
        old = [self.file(f"stems/track.piano.{B}.{k}") for k in ("mid", "wav")] + [self.file(f"synth/track.lead.{A}.npz", [])]
        sung = [self.file(f"synth/track.chop.{A}.npz", ["四国めたん"]), self.file(f"synth/track.chop.{B}.npz")]
        for name in ("stems/mine.wav", "stems/track.piano.0123.wav", f"synth/track.lead.{A}.npy", f"{A}.wav", f"voice/{A}.wav",
                     f"voice/track.vocal.{A}.wav", f"stems/track.piano.{B}.wav.bak"):
            self.file(name)
        (self.root / f"stems/track.link.{B}.wav").symlink_to(used)
        (self.root / f"stems/track.folder.{B}.wav").mkdir()
        self.assertEqual(prune.sort({used}), (old, sung))

    def test_lists_first(self):
        used, old = self.file(f"stems/track.piano.{A}.wav"), self.file(f"stems/track.piano.{B}.wav")
        self.assertIn("nothing deleted", self.run_main({used}))
        self.assertTrue(old.exists())
        self.assertIn("deleted 1 files", self.run_main({used}, "--delete"))
        self.assertEqual((used.exists(), old.exists()), (True, False))

    def test_refuses_while_something_is_missing(self):
        old = self.file(f"stems/track.piano.{B}.wav")
        text = self.run_main({self.root / f"stems/track.piano.{A}.wav"}, "--delete")
        self.assertIn(f"build the songs first. Missing: track.piano.{A}.wav", text)
        self.assertTrue(old.exists())


if __name__ == "__main__":
    unittest.main()
