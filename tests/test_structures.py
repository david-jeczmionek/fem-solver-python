import numpy as np
import pytest

import femsolver as fs
from femsolver.elements.frame import hermite


def _rotation_3d(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def test_single_bar_axial_stiffness():
    t = fs.Truss([[0, 0], [3, 0]], [[0, 1]], E=10.0, A=3.0)
    res = t.solve({1: (3.0, 0.0)}, {0: (True, True), 1: (False, True)})
    # N = 3, elongation = N L / EA = 3 * 3 / 30
    assert res.axial_force[0] == pytest.approx(3.0)
    assert res.elongation[0] == pytest.approx(0.3)
    assert res.stress[0] == pytest.approx(1.0)


def test_truss_forces_invariant_under_rigid_rotation():
    nodes = np.array([[0, 0, 0], [2, 0, 0], [1, 1.5, 0], [1, 0.5, 2.0]], float)
    members = np.array([[0, 3], [1, 3], [2, 3], [0, 1], [1, 2], [2, 0]])
    F = np.array([0.5, -1.0, -3.0])
    sup = {0: (True, True, True), 1: (True, True, True), 2: (True, True, True)}
    base = fs.Truss(nodes, members, 1.0, 1.0).solve({3: F}, sup)
    R = _rotation_3d([1, 2, 3], 0.7)
    rot = fs.Truss(nodes @ R.T, members, 1.0, 1.0).solve({3: R @ F}, sup)
    assert np.allclose(base.axial_force, rot.axial_force)
    assert np.allclose(rot.displacement, base.displacement @ R.T)


def test_truss_mechanism_detected():
    # a square without diagonal is a mechanism
    nodes = [[0, 0], [1, 0], [1, 1], [0, 1]]
    members = [[0, 1], [1, 2], [2, 3], [3, 0]]
    with pytest.raises(fs.SingularStiffnessError):
        fs.Truss(nodes, members, 1.0, 1.0).solve({2: (1.0, 0.0)}, {0: (True, True), 1: (False, True)})


def test_truss_reactions_balance():
    nodes = np.array([[0, 0], [4, 0], [8, 0], [2, 3], [6, 3]], float)
    members = [[0, 1], [1, 2], [0, 3], [3, 1], [1, 4], [4, 2], [3, 4]]
    loads = {3: (2.0, -5.0), 4: (0.0, -7.0)}
    res = fs.Truss(nodes, members, 1.0, 1.0).solve(loads, {0: (True, True), 2: (False, True)})
    applied = np.sum([v for v in loads.values()], axis=0)
    assert np.allclose(res.reactions.sum(axis=0) + applied, 0.0)


def test_hermite_functions_interpolate_nodal_values():
    L = 2.5
    H, dH = hermite(np.array([0.0, 1.0]), L)
    assert np.allclose(H, [[1, 0, 0, 0], [0, 0, 1, 0]])
    assert np.allclose(dH, [[0, 1, 0, 0], [0, 0, 0, 1]])


def test_global_and_local_distributed_loads_agree_on_horizontal_member():
    nodes = [[0, 0], [3, 0]]
    fr = fs.Frame2D(nodes, [[0, 1]], 1e3, 1.0, 0.1)
    sup = {0: (True, True, True)}
    r1 = fr.solve({}, sup, [fs.DistributedLoad(0, (0.0, -2.0), (0.0, -5.0), "local")])
    r2 = fr.solve({}, sup, [fs.DistributedLoad(0, (0.0, -2.0), (0.0, -5.0), "global")])
    assert np.allclose(r1.displacement, r2.displacement)
    # cantilever under linearly varying load: root moment = int q x dx
    q0, q1, L = 2.0, 5.0, 3.0
    assert r1.reactions[0, 2] == pytest.approx(q0 * L**2 / 2 + (q1 - q0) * L**2 / 3)


def test_internal_moment_diagram_matches_end_forces():
    L, w = 4.0, 3.0
    fr = fs.Frame2D([[0, 0], [L, 0]], [[0, 1]], 1e4, 1.0, 1.0)
    res = fr.solve({}, {0: (True, True, False), 1: (False, True, False)},
                   [fs.DistributedLoad(0, (0.0, -w)), fs.PointLoad(0, 1.0, (0.0, -2.0), moment=0.5)])
    d = res.internal_forces(0, 401)
    # end moments of a simply supported member are zero
    assert d["M"][0] == pytest.approx(0.0, abs=1e-10)
    assert d["M"][-1] == pytest.approx(0.0, abs=1e-9)
    # V = dM/dx away from the point load
    x, M, V = d["x"], d["M"], d["V"]
    dM = np.gradient(M, x)
    mask = np.abs(x - 1.0) > 0.05
    assert np.allclose(dM[mask][2:-2], V[mask][2:-2], atol=1e-2)


def test_axial_member_load_and_settlement():
    L, EA = 2.0, 100.0
    fr = fs.Frame2D([[0, 0], [L, 0]], [[0, 1]], EA, 1.0, 1.0)
    res = fr.solve({}, {0: (True, True, True), 1: (True, True, True)},
                   settlements={1: (0.01, 0.0, 0.0)})
    assert res.internal_forces(0)["N"][0] == pytest.approx(EA * 0.01 / L)


def test_portal_frame_global_equilibrium():
    h, L = 3.0, 5.0
    nodes = [[0, 0], [0, h], [L, h], [L, 0]]
    members = [[0, 1], [1, 2], [2, 3]]
    fr = fs.Frame2D(nodes, members, 2e8, 1e-2, 1e-4)
    loads = [fs.DistributedLoad(1, (0.0, -10.0), axes="global")]
    res = fr.solve({1: (4.0, 0.0, 0.0)}, {0: (True, True, True), 3: (True, True, True)}, loads)
    Rx, Ry, Mz = res.reactions.sum(axis=0)
    assert Rx == pytest.approx(-4.0)
    assert Ry == pytest.approx(10.0 * L)
    # moments about node 0 of reactions + applied loads vanish
    m_react = np.sum(np.array(nodes)[:, 0] * res.reactions[:, 1] - np.array(nodes)[:, 1] * res.reactions[:, 0])
    m_applied = -4.0 * h - 10.0 * L * L / 2
    assert m_react + Mz + m_applied == pytest.approx(0.0, abs=1e-8)
