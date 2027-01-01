"""Integration checks using the installed SpessaSynth Core and GeneralUser GS. Those of SGM are skipped without it."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import mido
import numpy as np
import soundfile as sf

from studio import render
from studio.paths import FONTS
from studio.score import LATENCY, LATENCY_SGM, Section


class RenderTests(unittest.TestCase):
    def synthesize(self, bank, program, font="gugs"):
        section = Section("probe", bars=1, tempo=120)
        part = section.part("probe", (bank, program), drum=bank == 128, human=(0, 0), gate=1, accent=0, font=font)
        part.add(0, 1, 38 if part.drum else 60, 90)
        with tempfile.TemporaryDirectory() as folder:
            mid = Path(folder) / "probe.mid"
            wav = mid.with_suffix(".wav")
            mid.write_bytes(render.stem_midi(part))
            seconds = mido.MidiFile(mid).length
            result = subprocess.run(["node", render.RENDERER, FONTS[font], mid, wav, str(render.SR)],
                                    capture_output=True, text=True, check=True)
            self.assertEqual(sf.info(wav).subtype, "FLOAT")
            samples = render.read_stem(wav)
        self.assertEqual(len(samples), round(seconds * render.SR))
        self.assertEqual(len(samples), render.length(part))
        start = round(render.PRE * render.SR)
        self.assertFalse(samples[:start].any())
        self.assertGreater(np.abs(samples[start:start + render.SR]).max(), 1e-4)
        return result.stdout.strip(), samples

    def test_gs_variation(self):
        gm, square = self.synthesize(0, 80)
        gs, sine = self.synthesize(8, 80)
        self.assertEqual(gm, "0:80 Square Lead")
        self.assertEqual(gs, "8:80 Sine Wave")
        self.assertFalse(np.allclose(square, sine))

    def test_drum_kit(self):
        self.assertEqual(self.synthesize(128, 16)[0], "128:16 Power")

    def test_missing_variation(self):
        with self.assertRaises(subprocess.CalledProcessError) as err:
            self.synthesize(99, 80)
        self.assertIn("Missing GS preset", err.exception.stderr)

    @unittest.skipUnless(FONTS["sgm"].exists(), "SGM V2.01 is not installed")
    def test_sgm(self):
        self.assertEqual(self.synthesize(0, 0, "sgm")[0], "0:0 Piano 1")
        self.assertEqual(self.synthesize(128, 30, "sgm")[0], "128:30 TR-909")
        with self.assertRaises(subprocess.CalledProcessError):
            self.synthesize(8, 24, "sgm")       # the ukulele is only in GeneralUser GS


class FontTests(unittest.TestCase):
    def test_part_over_section(self):
        self.assertEqual(Section("s").part("p", (0, 0)).font, "gugs")
        section = Section("s", font="sgm")
        self.assertEqual(section.part("p", (0, 0)).font, "sgm")
        self.assertEqual(section.part("q", (0, 0), font="gugs").font, "gugs")

    def test_unknown(self):
        with self.assertRaisesRegex(ValueError, "no SoundFont 'sgn', only gugs, sgm"):
            Section("s").part("p", (0, 0), font="sgn")

    def test_each_has_its_latency(self):
        start = {}
        for font in ("gugs", "sgm"):
            part = Section("s", font=font).part("p", (0, 40), human=(0, 0))
            part.add(1, 1, 60)
            part.events()
            start[font] = part.played[0][0]
        self.assertAlmostEqual(start["sgm"] - start["gugs"], (LATENCY[0, 40] - LATENCY_SGM[0, 40]) / 1000)

    def test_stems_are_kept_apart(self):
        """The same MIDI data, played by another SoundFont, is another file"""
        files = set()
        with mock.patch.object(render, "_engine_key", str.encode):
            for font in FONTS:
                part = Section("s", font=font).part("p", (0, 0))
                part.add(0, 1, 60)
                files.add(render.stem_file(part, b"midi"))
        self.assertEqual(len(files), 2)


if __name__ == "__main__":
    unittest.main()
