"""Exercise the handoff between component promotion and book deployment."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from preserve_component import EMBED, preserve  # noqa: E402
from deploy_component import BUNDLES, read_release  # noqa: E402


class PreserveTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.active = Path(temp.name) / "vol1"
        self.incoming = Path(temp.name) / "site"
        self.source = self.active / EMBED
        self.target = self.incoming / EMBED
        self.target.mkdir(parents=True)
        for name in (*BUNDLES, "other.txt"):
            (self.target / name).write_text("book")

    def pin(self, folder, version):
        folder.mkdir(parents=True, exist_ok=True)
        files = {}
        for name in BUNDLES:
            data = f"/*! SocratiQ {version} */\n// {name}".encode()
            (folder / name).write_bytes(data)
            files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        (folder / "release.json").write_text(json.dumps({
            "component": "socratiq", "schemaVersion": 1, "version": version, "files": files,
        }))

    def test_first_and_unpinned_builds(self):
        self.assertIsNone(preserve(self.active, self.incoming))
        self.source.mkdir(parents=True)
        (self.source / "reader.js").write_text("old")
        with self.assertRaisesRegex(ValueError, "Invalid destination"):
            preserve(self.active, self.incoming)
        self.assertEqual((self.target / "reader.js").read_text(), "book")
        (self.source / "study.js").write_text("old-study")
        self.assertEqual(preserve(self.active, self.incoming), "unversioned")
        self.assertEqual((self.target / "reader.js").read_text(), "old")
        self.assertEqual((self.target / "study.js").read_text(), "old-study")
        self.assertFalse((self.target / "release.json").exists())

    def test_active_rollback_wins_over_newer_archive(self):
        self.pin(self.source, "1.0.0")
        self.pin(self.active.parent / "socratiq/releases/2.0.0", "2.0.0")
        expected = read_release(self.source)
        (self.source / "other.txt").write_text("unrelated")
        self.assertEqual(preserve(self.active, self.incoming), "1.0.0")
        self.assertEqual(read_release(self.target, allow_extra=True), expected)
        self.assertEqual((self.target / "other.txt").read_text(), "book")

    def test_invalid_release_fails_before_copy(self):
        self.pin(self.source, "bad")
        with self.assertRaises(ValueError):
            preserve(self.active, self.incoming)
        self.pin(self.source, "1.2.3")
        (self.source / "study.js").write_text("corrupted")
        with self.assertRaises(ValueError):
            preserve(self.active, self.incoming)
        self.assertEqual((self.target / "reader.js").read_text(), "book")

    def test_no_aliases_or_implicit_promotion(self):
        self.pin(self.source, "1.2.3")
        (self.target / "study.js").unlink()
        (self.target / "study.js").symlink_to(self.target / "other.txt")
        with self.assertRaises(ValueError):
            preserve(self.active, self.incoming)
        self.assertEqual((self.target / "reader.js").read_text(), "book")
        self.assertEqual((self.target / "other.txt").read_text(), "book")
        (self.target / "study.js").unlink()
        self.pin(self.target, "1.2.4")
        with self.assertRaises(ValueError):
            preserve(self.active, self.incoming)
