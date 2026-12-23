"""Run from site/tensorworks with python3 -B -m unittest discover tests."""

import copy
import unittest

from build import HERE, ROOT, build, read_yaml, validate


class Curriculum(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_yaml(HERE / "curriculum.yml")
        cls.taxonomy = read_yaml(ROOT / "taxonomy/taxonomy.yml")

    def test_reject_broken_paths(self):
        for key, value in (
            ("passage", "vol3.operation"),
            ("chapter", "vol1/00_missing"),
            ("concepts", ["mlsys.fake"]),
            ("concepts", []),
            ("concepts", ["mlsys.batching"] * 2),
            ("level", 2),
            ("evidence", "  "),
            ("transfer", ""),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                rows = copy.deepcopy(self.rows)
                rows[0][key] = value
                validate(rows, self.taxonomy)

    def test_reject_duplicate_mission(self):
        with self.assertRaises(ValueError):
            validate(self.rows[:1] * 2, self.taxonomy)

    def test_relation_requires_an_explicit_link(self):
        rows = copy.deepcopy(self.rows)
        validate(rows, self.taxonomy)
        self.assertIn("mlsys.input-pipeline", rows[0]["related"])
        self.assertNotIn("mlsys.bottleneck-analysis", rows[0]["related"])

    def test_no_nested_script_breakout(self):
        self.assertEqual(build().lower().count("</script>"), 1)
