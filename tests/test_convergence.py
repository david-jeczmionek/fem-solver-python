"""Observed convergence rates must match the a priori estimates (small meshes, fast)."""

import pytest

from femsolver.convergence import THEORETICAL, cantilever_study, fit_rate, lame_study

MESHES = {"T3": [4, 8, 16], "Q4": [2, 4, 8], "T6": [2, 4, 8], "Q8": [2, 4, 8]}


@pytest.mark.parametrize("element", ["T3", "Q4", "T6", "Q8"])
def test_cantilever_rates(element):
    rows = cantilever_study(element, MESHES[element])
    h = [r["h"] for r in rows]
    p_energy, p_l2 = THEORETICAL[element]
    assert fit_rate(h, [r["energy_error_rel"] for r in rows]) == pytest.approx(p_energy, abs=0.15)
    # L2 rate no more than 0.25 below theory (T6 runs above theory over this
    # pre-asymptotic range, see README)
    assert fit_rate(h, [r["l2_error_rel"] for r in rows]) > p_l2 - 0.25


@pytest.mark.parametrize("element", ["Q4", "Q8"])
def test_curved_boundary_rates(element):
    """Q4 and isoparametric Q8 keep their energy-norm order on the curved cylinder walls."""
    rows = lame_study(element, [4, 8, 16])
    rate = fit_rate([r["h"] for r in rows], [r["energy_error_rel"] for r in rows])
    assert rate == pytest.approx(THEORETICAL[element][0], abs=0.15)
