"""The `binder fix` command."""

import pytest

from binder.cli.commands.maintenance import MaintenanceCommand


@pytest.mark.parametrize("volume", ["vol1", "vol2"])
def test_fix_bib_leaves_the_shared_bibliography_alone(volume, tmp_path, monkeypatch, capsys):
    # The script is found from any folder, so the reason is the volume, not a missing file.
    monkeypatch.chdir(tmp_path)
    command = object.__new__(MaintenanceCommand)
    assert command._maintain_volume_bib(volume) is False
    output = capsys.readouterr().out
    assert "uses the shared bibliography" in " ".join(output.split())
    assert "Script not found" not in output
