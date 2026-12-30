"""Cross-backend exact parity tests: native C++17 core vs pure-Python mirror."""

import numpy as np
import pytest

from ets import backend
from ets.market import ETSMarketConfig


@pytest.mark.skipif(not backend.CPP_AVAILABLE, reason="C++17 core not built")
def test_firm_dp_exact_parity():
    p = np.linspace(35.0, 65.0, 10)
    rc = backend.solve_firm_dp(10, 41, -10.0, 80.0, 15.0, 2.5, 35.0, 40.0, 5.0, 32.0, 100.0, 0.96, p, n_quad=5, force_ref=False)
    rp = backend.solve_firm_dp(10, 41, -10.0, 80.0, 15.0, 2.5, 35.0, 40.0, 5.0, 32.0, 100.0, 0.96, p, n_quad=5, force_ref=True)
    assert rc["v0"] == pytest.approx(rp["v0"], rel=1e-10, abs=1e-10)
    assert np.allclose(rc["abate_path"], rp["abate_path"], atol=1e-10)


@pytest.mark.skipif(not backend.CPP_AVAILABLE, reason="C++17 core not built")
def test_mfg_equilibrium_exact_parity():
    cfg = ETSMarketConfig()
    arr = cfg.arrays()
    for msr in (False, True):
        rc = backend.solve_mfg_equilibrium(
            arr["type_weights"], arr["c_abate"], arr["a_max"], arr["e_baseline"], arr["cap_path"],
            cfg.b0_total, msr_enabled=msr, force_ref=False,
        )
        rp = backend.solve_mfg_equilibrium(
            arr["type_weights"], arr["c_abate"], arr["a_max"], arr["e_baseline"], arr["cap_path"],
            cfg.b0_total, msr_enabled=msr, force_ref=True,
        )
        assert np.allclose(rc["price"], rp["price"], rtol=1e-10, atol=1e-10)
        assert np.allclose(rc["tnac"], rp["tnac"], rtol=1e-10, atol=1e-10)
        assert np.allclose(rc["cancelled"], rp["cancelled"], rtol=1e-10, atol=1e-10)
