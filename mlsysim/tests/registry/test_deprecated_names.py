import warnings

import pytest

from mlsysim import Systems


def test_gxdr_warns_only_on_access():
    fabrics = Systems.Fabrics
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        gdr = fabrics.InfiniBand_GDR
        assert sum(entry is gdr for entry in fabrics.list()) == 1
        assert any(entry is gdr for entry in Systems.list())

    with pytest.warns(DeprecationWarning, match=r"InfiniBand_GXDR.*0\.5\.0.*InfiniBand_GDR") as caught:
        assert fabrics.InfiniBand_GXDR is gdr
    assert caught[0].filename == __file__
