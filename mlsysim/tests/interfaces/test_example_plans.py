"""Every example plan does what its first comment says."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from mlsysim.cli.main import app

PLANS = Path(__file__).resolve().parents[2] / "examples" / "yaml"
# 0 = fits, 2 = does not fit, 3 = misses a limit the plan sets
EXPECTED = {
    "03_multi_node_cluster.yaml": 0,
    "test_assert_plan.yaml": 3,
    "test_fleet_plan.yaml": 2,
    "test_plan.yaml": 0,
}


def test_every_plan_is_listed():
    assert {p.name for p in PLANS.glob("*.yaml")} == set(EXPECTED)


@pytest.mark.parametrize("name,code", EXPECTED.items())
def test_plan_exit_code(name, code):
    assert CliRunner().invoke(app, ["eval", str(PLANS / name)]).exit_code == code


def test_version_flag_prints_the_package_version():
    import mlsysim

    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == f"mlsysim {mlsysim.__version__}"
