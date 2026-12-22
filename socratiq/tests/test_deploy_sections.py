"""Check the pre-release list of sections whose saved progress would be lost."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/dropped_sections.py"


class DroppedSectionsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.git("init", "-q")
        self.git("config", "commit.gpgsign", "false")
        # Settings that some maintainers have.
        self.git("config", "grep.lineNumber", "true")
        self.git("config", "color.ui", "always")
        self.git("config", "user.email", "fixture@example.org")
        self.git("config", "user.name", "Fixture")
        (self.root / "socratiq").mkdir()
        self.save({
            "01_a/01_a.qmd": "# A {#sec-a}\n## Kept {#sec-kept}\n## Renamed {.x #sec-old_1}\n## Demoted {#sec-demoted}\n"
                             "### Detail {#sec-detail}\n## Extra {#sec-extra .unnumbered}\n",
            "02_b/02_b.qmd": "## Moved {#sec-moved}\n## Other {#sec-other}\n",
        })
        self.git("tag", "live")

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True)

    def save(self, chapters):
        for name, text in chapters.items():
            path = self.root / "books" / name if name.startswith("vol") else self.root / "books/vol1" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        self.git("add", ".")
        self.git("commit", "-qm", "book")

    def check(self, *arguments, folder="."):
        return subprocess.run([sys.executable, str(SCRIPT), *arguments], cwd=self.root / folder,
                              capture_output=True, text=True)

    def test_list_only_tracked_sections_from_any_folder(self):
        self.save({
            "01_a/01_a.qmd": "# A {#sec-a}\n## Kept {#sec-kept}\n## Renamed {.x #sec-old_2}\n### Demoted {#sec-demoted}\n"
                             "## Moved {#sec-moved}\n",
            "02_b/02_b.qmd": "## Other, retitled {#sec-other}\n",
        })
        for folder in (".", "socratiq"):
            result = self.check("vol1=live", folder=folder)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.splitlines(), [
                "vol1: 3 of 5 tracked sections in live are gone",
                "  books/vol1/01_a/01_a.qmd#sec-demoted",
                "  books/vol1/01_a/01_a.qmd#sec-old_1",
                "  books/vol1/02_b/02_b.qmd#sec-moved",
            ])

    def test_check_each_volume_against_its_own_release(self):
        self.save({"vol3/appendix/tools.qmd": "## Tools {#sec-tools}\n", "vol3/parts/one.qmd": "## Part {#sec-part}\n"})
        self.git("tag", "live3")
        self.save({"vol3/appendix/tools.qmd": "## Tools {#sec-toolbox}\n", "vol3/parts/one.qmd": "Part\n"})
        result = self.check("vol1=live", "vol3=live3")
        self.assertEqual(result.stdout.splitlines(), [
            "vol1: 0 of 5 tracked sections in live are gone",
            "vol3: 1 of 1 tracked sections in live3 are gone",
            "  books/vol3/appendix/tools.qmd#sec-tools",
        ])

    def test_a_wrong_tag_volume_or_argument_fails(self):
        for argument in ("vol1=missing", "vol9=live", "live"):
            result = self.check(argument)
            self.assertNotEqual(result.returncode, 0, argument)
            self.assertEqual(result.stdout, "")
            self.assertTrue(result.stderr.strip())


if __name__ == "__main__":
    unittest.main()
