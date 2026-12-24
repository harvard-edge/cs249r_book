"""Use an installed mlsysim the way a new user would.

Usage: python smoke_test.py PLAN.yaml

Run it from outside the source tree so that Python imports the installed package.
It needs no optional extras.
"""

import importlib
import pkgutil
import subprocess
import sys
from pathlib import Path

# Modules that need an extra (viz, labs, opt), and the packages those extras install.
EXTRAS = {"matplotlib", "marimo", "plotly", "scipy", "ortools", "pandas", "IPython"}


def main(plan):
    import mlsysim
    from mlsysim import Engine, Hardware, Models

    print("mlsysim", mlsysim.__version__, "from", Path(mlsysim.__file__).parent)
    result = Engine.solve(Models.Vision.ResNet50, Hardware.Cloud.H100, batch_size=8)
    assert result.feasible and result.latency.m_as("ms") > 0

    skipped = []
    for module in pkgutil.walk_packages(mlsysim.__path__, "mlsysim.", onerror=lambda name: None):
        if module.name.endswith("__main__"):
            continue
        try:
            importlib.import_module(module.name)
        except ImportError as error:
            if (error.name or "").split(".")[0] not in EXTRAS and "mlsysim[" not in str(error):
                raise
            skipped.append(module.name)
    print("Need an extra:", ", ".join(skipped) or "none")

    for arguments in (["--version"], ["zoo", "hardware"], ["eval", "ResNet50", "H100"], ["eval", plan]):
        subprocess.run([sys.executable, "-m", "mlsysim", *arguments], check=True, stdout=subprocess.DEVNULL)
    print("Commands ran.")


if __name__ == "__main__":
    main(sys.argv[1])
