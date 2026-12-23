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
        self.git("config", "tag.gpgsign", "false")
        self.git("config", "user.email", "fixture@example.org")
        self.git("config", "user.name", "Fixture")
        self.publish("vol1/01_a/01_a.html", "kept", "old_1", "demoted", "extra unnumbered", "part unlisted")
        self.publish("vol1/02_b/02_b.html", "moved", "other")
        self.publish("vol1/parts/one.html", "part")
        self.publish("vol3/appendices/tools.html", "tools")
        self.save({
            "socratiq/README.md": "SocratiQ",
            "books/config/_quarto-html-vol1.yml": self.config("vol1/01_a/01_a", "vol1/02_b/02_b"),
            "books/config/_quarto-html-vol3.yml": self.config("vol3/appendices/tools"),
            "books/vol1/01_a/01_a.qmd": "# A {#sec-a}\n## Kept {#sec-kept}\n## Renamed {.x #sec-old_1}\n## Demoted {#sec-demoted}\n",
            "books/vol1/02_b/02_b.qmd": "## Moved {#sec-moved}\n## Other {#sec-other}\n",
            "books/vol3/appendices/tools.qmd": "## Tools {#sec-tools}\n",
        })

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True)

    @staticmethod
    def config(*pages):
        return "book:\n  render:\n" + "".join(f"    - {page}.qmd\n" for page in pages)

    def save(self, files):
        for name, text in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        self.git("add", ".")
        self.git("commit", "-qm", "book")

    def publish(self, page, *sections):
        """Add a page to the published site, with the markup that Quarto writes."""
        rows = []
        for section in sections:
            name, *classes = section.split()
            rows.append(f'<section id="sec-{name}" class="{" ".join(["level2", *classes, "page-columns"])}">')
            rows.append(f'<section id="sec-{name}-detail" class="level3">')
        self.save({page: "\n".join(rows)})
        self.git("update-ref", "refs/remotes/origin/gh-pages", "HEAD")

    def check(self, *arguments, folder="."):
        return subprocess.run([sys.executable, str(SCRIPT), *arguments], cwd=self.root / folder,
                              capture_output=True, text=True)

    def test_nothing_is_gone_from_an_unchanged_book(self):
        result = self.check("vol1", "vol3")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ["vol1: 0 of 5 published sections are gone",
                                                      "vol3: 0 of 1 published sections are gone"])

    def test_list_only_tracked_sections_from_any_folder(self):
        self.save({
            "books/vol1/01_a/01_a.qmd": "# A {#sec-a}\n## Kept {#sec-kept}\n## Renamed {.x #sec-old_2}\n"
                                        "### Demoted {#sec-demoted}\n## Moved {#sec-moved}\n",
            "books/vol1/02_b/02_b.qmd": "## Other, retitled {#sec-other .unnumbered}\n",
        })
        for folder in (".", "socratiq"):
            result = self.check("vol1", folder=folder)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.splitlines(), [
                "vol1: 4 of 5 published sections are gone",
                "  vol1/01_a/01_a#sec-demoted",
                "  vol1/01_a/01_a#sec-old_1",
                "  vol1/02_b/02_b#sec-moved",
                "  vol1/02_b/02_b#sec-other",
            ])

    def test_a_chapter_that_leaves_the_website_is_gone(self):
        self.save({"books/config/_quarto-html-vol1.yml": self.config("vol1/01_a/01_a") + "    # - vol1/02_b/02_b.qmd\n"})
        self.assertEqual(self.check("vol1").stdout.splitlines(), [
            "vol1: 2 of 5 published sections are gone",
            "  vol1/02_b/02_b#sec-moved",
            "  vol1/02_b/02_b#sec-other",
        ])

    def test_a_wrong_volume_or_missing_site_fails(self):
        def refused(*arguments):
            result = self.check(*arguments)
            self.assertNotEqual(result.returncode, 0, arguments)
            self.assertEqual(result.stdout, "")
            self.assertTrue(result.stderr.strip())

        refused()
        refused("vol9")
        refused("live")
        self.publish("vol1/01_a/01_a.html", "extra unnumbered")
        self.publish("vol1/02_b/02_b.html")
        refused("vol1")
        self.git("update-ref", "-d", "refs/remotes/origin/gh-pages")
        refused("vol1")


if __name__ == "__main__":
    unittest.main()
