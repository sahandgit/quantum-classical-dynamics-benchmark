import numpy as np

from qcle_vs_pbme.models import TullyModel, TullyParams
from qcle_vs_pbme.mint import PBMEMIntDynamics, PBMEMIntParams, pack_z


def test_mint_single_step_finite():
    model = TullyModel(TullyParams.defaults("dual"))
    dyn = PBMEMIntDynamics(model=model, params=PBMEMIntParams(mass=2000.0, hbar=1.0))
    z0 = pack_z(
        R=-10.0,
        P=30.0,
        r=np.array([np.sqrt(2.0), 0.0]),
        p=np.array([np.sqrt(2.0), 0.0]),
    )
    z1 = dyn.step(z0, dt=0.1)
    assert z1.shape == z0.shape
    assert np.all(np.isfinite(z1))
