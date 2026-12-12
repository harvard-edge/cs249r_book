"""JetPack 6.2, Table 2, original module configurations before Super Mode."""

import pytest

from mlsysim import Hardware, Q_


@pytest.mark.parametrize(
    "module,gpu_tops,dla_tops",
    [
        (Hardware.Edge.JetsonOrinNano, 20, 0),
        (Hardware.Edge.JetsonOrinNX, 30, 20),
    ],
)
def test_dense_int8_peak_counts_only_dense_engine_rates(module, gpu_tops, dla_tops):
    dense = Q_(gpu_tops + dla_tops, "TOPS")
    assert module.peak_for_precision("int8") == dense
    assert module.peak_for_precision("int8_sparse") == 2 * dense
