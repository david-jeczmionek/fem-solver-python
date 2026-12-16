"""Superconvergent patch recovery and the ZZ error estimator."""

import json
from pathlib import Path

import numpy as np
import pytest

import femsolver as fs
from femsolver import mesh as fm
from femsolver import problems
from femsolver.recovery import recover_stress, recovered_error, zz_estimate

MAT = fs.plane_stress(1000.0, 0.3)
RESULTS = Path(__file__).resolve().parents[1] / "results"


def _solution_from_field(mesh, u_field):
    model = fs.Solid2D(mesh, MAT)
    u = u_field(mesh.nodes).ravel()
    return fs.Solution(model, u, np.zeros(model.n_dofs), np.zeros(model.n_dofs))


def _stress_of_quadratic_u(x):
    """Stress of u = (x^2 + 0.5 x y, x y - 0.3 y^2) / 1000 (linear stress)."""
    exx, eyy = (2 * x[:, 0] + 0.5 * x[:, 1]) / 1e3, (x[:, 0] - 0.6 * x[:, 1]) / 1e3
    gxy = (0.5 * x[:, 0] + x[:, 1]) / 1e3
    return np.column_stack([exx, eyy, gxy]) @ MAT.D.T


@pytest.mark.parametrize("el, offset", [("T6", 0.25), ("Q9", 0.25), ("Q8", 0.0)])
def test_recovery_is_exact_for_stresses_in_the_patch_space(el, offset):
    """A linear stress field is reproduced by every quadratic patch fit, so eta = 0.

    Q8 only on rectangles: on trapezoids its space does not contain the quadratic u.
    """
    m = fm.trapezoidal_rectangle(3.0, 2.0, 6, 4, el, offset=offset)

    def u(x):
        return (
            np.column_stack(
                [x[:, 0] ** 2 + 0.5 * x[:, 0] * x[:, 1], x[:, 0] * x[:, 1] - 0.3 * x[:, 1] ** 2]
            )
            / 1e3
        )

    sol = _solution_from_field(m, u)
    s_star = recover_stress(sol)
    assert np.allclose(s_star, _stress_of_quadratic_u(m.nodes), rtol=1e-9, atol=1e-12)
    eta, eta_cell = zz_estimate(sol, s_star)
    assert eta < 1e-10 and eta_cell.shape == (m.n_cells,)


@pytest.mark.parametrize("el", ["T3", "Q4", "QM6"])
def test_recovery_is_exact_for_constant_stress(el):
    m = fm.plate_with_hole(1.0, 3.0, n_arc=3, n_radial=3, element=el)
    eps = np.array([1e-3, -2e-4, 5e-4])

    def u(x):
        return np.column_stack([eps[0] * x[:, 0] + eps[2] * x[:, 1], eps[1] * x[:, 1]])

    s_star = recover_stress(_solution_from_field(m, u))
    assert np.allclose(s_star, MAT.D @ eps, rtol=1e-10)


def test_every_node_gets_a_value_on_a_corner_triangle_mesh():
    """T3 on a 2 x 2 grid: the corner cell (n-1, 0)-(n, 0)-(n, 1) has no interior vertex."""
    m = fm.rectangle(2.0, 2.0, 2, 2, "T3")
    s_star = recover_stress(_solution_from_field(m, lambda x: 1e-3 * x))
    assert np.all(np.isfinite(s_star))
    assert np.allclose(s_star, MAT.D @ [1e-3, 1e-3, 0.0])


@pytest.mark.parametrize("el", ["Q4", "Q8", "T6"])
def test_effectivity_near_one_and_recovered_stress_better(el):
    pr = problems.cantilever(el, 8)
    err, _ = pr.solution.energy_error(pr.exact.stress)
    s_star = recover_stress(pr.solution)
    eta, _ = zz_estimate(pr.solution, s_star)
    assert eta / err == pytest.approx(1.0, abs=0.05)
    assert recovered_error(pr.solution, pr.exact.stress, s_star) < 0.25 * err


def test_committed_row_matches_a_fresh_run():
    d = json.loads((RESULTS / "error_estimator.json").read_text())
    stored = next(r for r in d["cantilever_trapezoids"]["Q8"] if r["n"] == 4)
    pr = problems.cantilever("Q8", 4, trapezoid_offset=0.25)
    err, ref = pr.solution.energy_error(pr.exact.stress)
    eta, _ = zz_estimate(pr.solution)
    assert err / ref == pytest.approx(stored["error_rel"], rel=1e-4)
    assert eta / err == pytest.approx(stored["effectivity"], rel=1e-4)


def test_committed_effectivities_tend_to_one():
    """On the finest mesh of every problem the estimate is within 10% of the true error."""
    d = json.loads((RESULTS / "error_estimator.json").read_text())
    for name in ("cantilever_rectangles", "cantilever_trapezoids", "kirsch"):
        for el, rows in d[name].items():
            assert rows[-1]["effectivity"] == pytest.approx(1.0, abs=0.1), (name, el)
