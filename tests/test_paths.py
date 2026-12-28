import tempfile
import unittest
from pathlib import Path

from studio.paths import asset, find_project


class PathTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.project = self.root / "project"
        (self.project / "songs" / "demo").mkdir(parents=True)

    def test_project_is_found_from_inside(self):
        (self.project / "pyproject.toml").touch()
        self.assertEqual(find_project(self.project / "songs" / "demo"), self.project)
        self.assertEqual(find_project(self.project), self.project)

    def test_start_is_the_fallback(self):
        self.assertEqual(find_project(self.project / "songs"), self.project / "songs")

    def test_project_asset_wins_over_shared(self):
        home = self.root / "home"
        self.assertEqual(asset(self.project, home, "voicevox"), home / "voicevox")
        (self.project / "voicevox").mkdir()
        self.assertEqual(asset(self.project, home, "voicevox"), self.project / "voicevox")


if __name__ == "__main__":
    unittest.main()
