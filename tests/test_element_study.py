"""Q9 / QM6 / trapezoidal-mesh results: committed files agree with the code and with each other."""

import json
from pathlib import Path

import pytest

from femsolver import problems
from femsolver.convergence import aspect_ratio_study, fit_rate, incompressibility_study

RESULTS = Path(__file__).resolve().parents[1] / "results"


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


@pytest.mark.parametrize("element", ["T3", "Q4", "T6", "Q8"])
def test_rectangle_rows_repeat_the_convergence_study(element):
    """The rectangle meshes of distorted_mesh.json are the meshes of convergence_cantilever.json."""
    old = {r["ny"]: r for r in load("convergence_cantilever")["rows"][element]}
    rows = load("distorted_mesh")["rectangles"][element]["rows"]
    common = [r for r in rows if r["ny"] in old]
    assert len(common) >= 4
    for r in common:
        assert r["energy_error_rel"] == pytest.approx(old[r["ny"]]["energy_error_rel"], rel=1e-4)
        assert r["l2_error_rel"] == pytest.approx(old[r["ny"]]["l2_error_rel"], rel=1e-4)


@pytest.mark.parametrize("element", ["QM6", "Q8", "Q9"])
def test_trapezoid_row_matches_a_fresh_solve(element):
    stored = load("distorted_mesh")["trapezoids"][element]["rows"]
    row = next(r for r in stored if r["ny"] == 4)
    pr = problems.cantilever(element, 4, trapezoid_offset=0.25)
    e, ref = pr.solution.energy_error(pr.exact.stress)
    l2, l2ref = pr.solution.l2_error(pr.exact.displacement)
    assert pr.model.n_dofs == row["n_dofs"]
    assert e / ref == pytest.approx(row["energy_error_rel"], rel=1e-4)
    assert l2 / l2ref == pytest.approx(row["l2_error_rel"], rel=1e-4)


def test_q8_loses_an_order_on_trapezoids_and_q9_does_not():
    """The committed rates: Arnold-Boffi-Falk order loss for Q8 only."""
    d = load("distorted_mesh")
    trap, rect = d["trapezoids"], d["rectangles"]
    assert trap["Q8"]["rate_energy"] == pytest.approx(1.0, abs=0.1)
    assert trap["Q8"]["rate_l2"] == pytest.approx(2.0, abs=0.3)
    assert rect["Q8"]["rate_energy"] == pytest.approx(2.0, abs=0.05)
    for el in ("T6", "Q9"):
        assert trap[el]["rate_energy"] == pytest.approx(2.0, abs=0.1)
    for el in ("T3", "Q4", "QM6"):
        assert trap[el]["rate_energy"] == pytest.approx(1.0, abs=0.1)


def test_q8_order_loss_shows_on_small_meshes():
    """Fast version of the committed study: Q8 energy rate near 1 on trapezoids, Q9 near 2."""
    rates = {}
    for el in ("Q8", "Q9"):
        h, err = [], []
        for ny in (4, 8, 16):
            pr = problems.cantilever(el, ny, trapezoid_offset=0.25)
            e, ref = pr.solution.energy_error(pr.exact.stress)
            h.append(1.0 / ny)
            err.append(e / ref)
        rates[el] = fit_rate(h, err)
    assert rates["Q8"] < 1.2
    assert rates["Q9"] > 1.85


def test_locking_rows_match_a_fresh_run():
    d = load("locking_qm6_q9")
    for el in ("QM6", "Q9"):
        stored = d["aspect_ratio_cantilever"]["rows"][el]
        new = aspect_ratio_study(el, [r["aspect_ratio"] for r in stored])
        for a, b in zip(stored, new):
            assert b["tip_over_exact"] == pytest.approx(a["tip_over_exact"], rel=1e-8)
    stored = d["incompressibility_cylinder"]["rows"]["QM6"][-1]
    new = incompressibility_study("QM6", [stored["nu"]])[0]
    assert new["u_r_a_rel_error"] == pytest.approx(stored["u_r_a_rel_error"], rel=1e-4)


def test_qm6_removes_the_q4_locking():
    q4 = load("locking")
    qm6 = load("locking_qm6_q9")
    bend_q4 = q4["aspect_ratio_cantilever"]["rows"]["Q4"][-1]["tip_over_exact"]
    bend_qm6 = qm6["aspect_ratio_cantilever"]["rows"]["QM6"][-1]["tip_over_exact"]
    assert bend_q4 < 0.2 and bend_qm6 > 0.9
    vol_q4 = q4["incompressibility_cylinder"]["rows"]["Q4"][-1]["u_r_a_rel_error"]
    vol_qm6 = qm6["incompressibility_cylinder"]["rows"]["QM6"][-1]["u_r_a_rel_error"]
    assert vol_q4 > 0.4 and vol_qm6 < 2e-3
