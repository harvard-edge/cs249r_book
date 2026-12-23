"""An untouched student notebook must earn no points.

Until 2026-12-23, 573 of 1,915 points went to cells that test only the code
students receive already written.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_untouched_notebooks_earn_no_points():
    result = subprocess.run(
        [sys.executable, "tools/check_grading_holes.py", "--verbose"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert result.returncode == 0, result.stdout + result.stderr
