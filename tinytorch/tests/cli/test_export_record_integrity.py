"""
A damaged .tito/exports.json must be kept, not silently erased.
"""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from tito.commands.module import workflow

# --- export record ---

def test_damaged_export_record_is_kept_on_next_save(tmp_path):
    rec = tmp_path / ".tito" / workflow.EXPORT_RECORD_FILE
    rec.parent.mkdir()
    rec.write_text('{"modules": {"01"')
    assert workflow.load_export_records(tmp_path) == {}
    nb_dir = tmp_path / "modules" / "01_tensor"
    nb_dir.mkdir(parents=True)
    nb = nb_dir / "tensor.ipynb"
    nb.write_text(json.dumps({"cells": [{"cell_type": "code", "source": "#| export\nx = 1"}]}))
    workflow.record_module_export(tmp_path, "01_tensor")
    assert list(rec.parent.glob("exports.json.unreadable-*")), "damaged record was erased"
    assert "01" in workflow.load_export_records(tmp_path)


