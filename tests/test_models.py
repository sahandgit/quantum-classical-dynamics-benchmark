import numpy as np

from qcle_vs_pbme.models import TullyModel, TullyParams


def test_tully_dual_shapes():
    model = TullyModel(TullyParams.defaults("dual"))
    R = np.linspace(-2.0, 2.0, 5)
    H = model.diabatic_potential(R)
    dH = model.d_diabatic_potential_dR(R)
    assert H.shape == (5, 2, 2)
    assert dH.shape == (5, 2, 2)
    assert np.all(np.isfinite(H))
    assert np.all(np.isfinite(dH))
