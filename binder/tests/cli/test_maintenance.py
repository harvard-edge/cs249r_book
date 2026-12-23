"""The `binder fix` command."""

import pytest

from binder.cli.commands.maintenance import MaintenanceCommand


@pytest.mark.parametrize("volume", ["vol1", "vol4", None])
def test_fix_bib_names_the_commands_for_the_shared_bibliography(volume, capsys):
    command = object.__new__(MaintenanceCommand)
    assert command._maintain_volume_bib(volume) is False
    output = " ".join(capsys.readouterr().out.split())
    assert "bibs/references.bib" in output and "bib normalize" in output
