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


@pytest.mark.parametrize("element", ["Q4", "T6", "Q8"])
def test_curved_boundary_rates(element):
    """Q4 and isoparametric T6/Q8 keep their energy-norm order on the curved cylinder walls."""
    rows = lame_study(element, [4, 8, 16])
    rate = fit_rate([r["h"] for r in rows], [r["energy_error_rel"] for r in rows])
    assert rate == pytest.approx(THEORETICAL[element][0], abs=0.15)


def test_kirsch_study_rate_and_kt():
    from femsolver.convergence import kirsch_study

    rows = kirsch_study("Q8", [4, 8, 16])
    assert fit_rate([r["h"] for r in rows], [r["energy_error_rel"] for r in rows]) > 1.7
    assert rows[-1]["kt"] == pytest.approx(3.0, rel=1e-2)
    assert rows[-1]["kt_error_rel"] == pytest.approx(abs(rows[-1]["kt"] - 3.0) / 3.0)


def test_straight_sided_quadratics_lose_l2_order_on_curved_wall():
    """Isoparametric edges give L2 order 3 on the Lamé cylinder; chords drop it to about 2."""
    from femsolver.convergence import lame_study

    h = lambda rows: [r["h"] for r in rows]  # noqa: E731
    curved = lame_study("T6", [4, 8, 16])
    straight = lame_study("T6", [4, 8, 16], straight_sided=True)
    r_c = fit_rate(h(curved), [r["l2_error_rel"] for r in curved])
    r_s = fit_rate(h(straight), [r["l2_error_rel"] for r in straight])
    assert r_c > r_s + 0.5


def test_absolute_error_matches_committed_result():
    """Pins the magnitude of the error norms, not only their slope."""
    import json
    from pathlib import Path

    stored = json.loads(
        (Path(__file__).parents[1] / "results" / "convergence_cantilever.json").read_text()
    )
    row = next(r for r in stored["rows"]["Q8"] if r["ny"] == 4)
    new = cantilever_study("Q8", [4])[0]
    # The error norms are about 3e-6, so solver round-off, which differs between BLAS builds
    # (the committed values come from an Arm Mac, CI runs on x86), moves them in the 6th digit;
    # rel=1e-4 still pins their magnitude.
    assert new["energy_error_rel"] == pytest.approx(row["energy_error_rel"], rel=1e-4)
    assert new["l2_error_rel"] == pytest.approx(row["l2_error_rel"], rel=1e-4)
