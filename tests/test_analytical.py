"""The reference solutions are themselves checked: compatibility, equilibrium and boundary conditions.

A wrong sign in an analytical formula would otherwise make a correct solver
look wrong (or a wrong solver look right).
"""

import numpy as np
import pytest

import femsolver as fs
from femsolver.analytical import Kirsch, Lame, TimoshenkoCantilever

H = 1e-5


def _strain_fd(disp, x):
    ex = np.array([H, 0.0])
    ey = np.array([0.0, H])
    dudx = (disp(x + ex) - disp(x - ex)) / (2 * H)
    dudy = (disp(x + ey) - disp(x - ey)) / (2 * H)
    return np.column_stack([dudx[:, 0], dudy[:, 1], dudx[:, 1] + dudy[:, 0]])


def _divergence_fd(stress, x):
    ex = np.array([H, 0.0])
    ey = np.array([0.0, H])
    dsx = (stress(x + ex) - stress(x - ex)) / (2 * H)
    dsy = (stress(x + ey) - stress(x - ey)) / (2 * H)
    return np.column_stack([dsx[:, 0] + dsy[:, 2], dsx[:, 2] + dsy[:, 1]])


def _check_field(sol, mat, pts, scale):
    eps = _strain_fd(sol.displacement, pts)
    sig = sol.stress(pts)
    assert np.allclose(eps @ mat.D.T, sig, atol=1e-6 * scale)
    assert np.allclose(_divergence_fd(sol.stress, pts), 0.0, atol=1e-5 * scale)


RNG = np.random.default_rng(1)


@pytest.mark.parametrize("plane", ["stress", "strain"])
def test_timoshenko_cantilever_is_consistent(plane):
    mat = fs.Elastic2D(1000.0, 0.3, plane)
    sol = TimoshenkoCantilever(2.0, 8.0, 1.0, mat)
    pts = np.column_stack([RNG.uniform(0, 8, 30), RNG.uniform(-0.5, 0.5, 30)])
    _check_field(sol, mat, pts, scale=10.0)
    # free top/bottom faces and support conditions at the origin
    top = np.column_stack([np.linspace(0, 8, 9), np.full(9, 0.5)])
    assert np.allclose(sol.stress(top)[:, 1:], 0.0, atol=1e-12)
    assert np.allclose(sol.displacement(np.array([[0.0, 0.0]])), 0.0)
    # end shear resultant equals P
    y = np.linspace(-0.5, 0.5, 2001)
    tau = sol.stress(np.column_stack([np.full_like(y, 8.0), y]))[:, 2]
    assert np.trapezoid(tau, y) == pytest.approx(2.0, rel=1e-6)


@pytest.mark.parametrize("plane", ["stress", "strain"])
def test_kirsch_is_consistent(plane):
    mat = fs.Elastic2D(1000.0, 0.25, plane)
    sol = Kirsch(1.0, 1.0, mat)
    r = RNG.uniform(1.1, 5.0, 30)
    th = RNG.uniform(0, 2 * np.pi, 30)
    pts = np.column_stack([r * np.cos(th), r * np.sin(th)])
    _check_field(sol, mat, pts, scale=1.0)
    # hole is traction free, Kt = 3, far field uniaxial
    srr, stt, srt = sol.polar_stress(np.ones(5), np.linspace(0, np.pi, 5))
    assert np.allclose(srr, 0.0) and np.allclose(srt, 0.0)
    assert sol.stress(np.array([[0.0, 1.0]]))[0, 0] == pytest.approx(3.0)
    assert np.allclose(sol.stress(np.array([[1e4, 2e4]])), [1.0, 0.0, 0.0], atol=1e-6)


@pytest.mark.parametrize("plane", ["stress", "strain"])
def test_lame_is_consistent(plane):
    mat = fs.Elastic2D(1000.0, 0.3, plane)
    sol = Lame(1.0, 1.0, 2.0, mat)
    r = RNG.uniform(1.05, 1.95, 30)
    th = RNG.uniform(0, 2 * np.pi, 30)
    pts = np.column_stack([r * np.cos(th), r * np.sin(th)])
    _check_field(sol, mat, pts, scale=1.0)
    assert sol.radial_stress(1.0) == pytest.approx(-1.0)
    assert sol.radial_stress(2.0) == pytest.approx(0.0, abs=1e-14)


def test_heywood_fit_values():
    from femsolver.analytical import heywood_kt_gross

    assert heywood_kt_gross(0.0) == pytest.approx(3.0)
    assert heywood_kt_gross(0.1) == pytest.approx((2.0 + 0.9**3) / 0.9)
