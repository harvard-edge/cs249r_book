import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("args", [
    ["eval", "ResNet50", "A100"],
    ["zoo", "hardware"],
    ["serve", "Llama3_8B", "H100"],
])
def test_legacy_output_encoding(args):
    def run(encoding):
        return subprocess.run(
            [sys.executable, "-m", "mlsysim.cli.main", *args],
            env=dict(os.environ, PYTHONIOENCODING=encoding),
            capture_output=True,
            check=True,
        )

    expected = run("utf-8")
    actual = run("cp1252")
    assert actual.stdout == expected.stdout
    assert actual.stderr == expected.stderr
