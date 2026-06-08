def test_import_package():
    import qcle_vs_pbme
    assert qcle_vs_pbme.__version__ == "0.1.0"

def test_import_core_modules():
    from qcle_vs_pbme import models, mint, sampling, qcle_grid
    assert models is not None
    assert mint is not None
    assert sampling is not None
    assert qcle_grid is not None

def test_import_public_runners():
    from qcle_vs_pbme.dynamics.se import run_tdse
    from qcle_vs_pbme.dynamics.qcle import run_qcle
    from qcle_vs_pbme.dynamics.pbme import run_pbme
    assert callable(run_tdse)
    assert callable(run_qcle)
    assert callable(run_pbme)
