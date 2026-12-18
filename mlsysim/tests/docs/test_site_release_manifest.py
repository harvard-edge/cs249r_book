"""Exercise the local manifest step from the live publication workflow."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml


REPO = Path(__file__).resolve().parents[3]
WORKFLOW = REPO / ".github/workflows/mlsysim-publish-live.yml"


@pytest.mark.skipif(not WORKFLOW.exists() or not shutil.which("bash"), reason="requires the repository workflow and bash")
def test_site_manifest_tracks_source_and_ignores_injected_pdfs(tmp_path):
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["build-and-deploy"]["steps"]
    emit_manifest = next(step["run"] for step in steps if "release.py emit-manifest" in step.get("run", ""))
    script = Path("scripts/version/release.py")
    (tmp_path / script.parent).mkdir(parents=True)
    shutil.copyfile(REPO / script, tmp_path / script)
    docs = tmp_path / "mlsysim/docs"
    docs.mkdir(parents=True)
    package = tmp_path / "mlsysim/mlsysim"
    package.mkdir()
    sources = [docs / "index.qmd", package / "__init__.py", package.parent / "pyproject.toml"]
    for path in sources:
        path.write_text("")

    def citation_hash():
        subprocess.run(
            ["bash", "-c", emit_manifest],
            cwd=tmp_path,
            env={**os.environ, "NEW_RELEASE_ID": "0.0.0"},
            check=True,
            capture_output=True,
        )
        return json.loads((docs / "_build/release-manifest.json").read_text())["releaseHash"]

    original = citation_hash()
    pdf_job = REPO / ".github/workflows/mlsysim-build-pdfs.yml"
    slide_steps = yaml.safe_load(pdf_job.read_text())["jobs"]["build-slides"]["steps"]
    slides = next(step["with"]["path"] for step in slide_steps if step.get("with", {}).get("name") == "MLSYSIM-Slides")
    for name in ["mlsysim-paper.pdf", *(Path(path).name for path in slides.split())]:
        (docs / name).write_bytes(b"%PDF-1.7\n%%EOF\n")
    assert citation_hash() == original

    for path in sources:
        path.write_text("\n")
        assert citation_hash() != original, path
        path.write_text("")
