import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import splu

import femsolver as fs
from femsolver import mesh as fm
from femsolver import problems, solver

ELEMS = ["T3", "Q4", "QM6", "T6", "Q8", "Q9"]
MAT = fs.plane_stress(200e3, 0.3, thickness=2.0)


@pytest.mark.parametrize("el", ELEMS)
def test_element_stiffness_symmetric_with_three_rigid_modes(el):
    m = fm.patch_mesh(el)
    ke = fs.Solid2D(m, MAT).element_stiffness()
    for k in ke:
        assert np.allclose(k, k.T, rtol=1e-12, atol=1e-9 * np.abs(k).max())
        w = np.linalg.eigvalsh(k)
        n_zero = np.sum(np.abs(w) < 1e-9 * w.max())
        assert n_zero == 3  # two translations + one rotation, no spurious modes
        assert w.min() > -1e-9 * w.max()


@pytest.mark.parametrize("el", ELEMS)
def test_rigid_body_motion_is_stress_free(el):
    m = fm.patch_mesh(el)
    model = fs.Solid2D(m, MAT)
    th = 1e-3
    u = np.column_stack([0.1 - th * m.nodes[:, 1], -0.2 + th * m.nodes[:, 0]])
    sol = fs.Solution(model, u.ravel(), np.zeros(model.n_dofs), np.zeros(model.n_dofs))
    _, s = sol.gauss_stress()
    assert np.abs(s).max() < 1e-9 * MAT.E * th
    assert np.abs(model.stiffness() @ u.ravel()).max() < 1e-9 * MAT.E


@pytest.mark.parametrize("el", ELEMS)
def test_traction_and_body_force_resultants(el):
    m = fm.plate_with_hole(1.0, 3.0, n_arc=4, n_radial=4, element=el)
    model = fs.Solid2D(m, MAT)
    right = m.edges_where(lambda x: np.isclose(x[:, 0], 3.0))
    f = model.traction_load(right, lambda x, n: np.column_stack([x[:, 1], np.zeros(len(x))]))
    # int_0^3 y dy * thickness
    assert f[0::2].sum() == pytest.approx(4.5 * MAT.thickness, rel=1e-12)
    fb = model.body_force_load((0.0, -9.81))
    area = 9.0 - np.pi / 4
    tol = 1e-2 if m.element.order == 1 else 1e-5
    assert fb[1::2].sum() == pytest.approx(-9.81 * area * MAT.thickness, rel=tol)


def test_pressure_acts_along_inward_normal():
    m = fm.annulus_sector(1.0, 2.0, 2, 8, "Q8")
    model = fs.Solid2D(m, MAT)
    inner = m.edges_where(lambda x: np.isclose(np.hypot(x[:, 0], x[:, 1]), 1.0))
    f = model.pressure_load(inner, 1.0).reshape(-1, 2)
    # pressure inside a quarter ring pushes outwards: resultant (1, 1) * a * t
    assert f.sum(axis=0) == pytest.approx([MAT.thickness, MAT.thickness], rel=1e-6)


@pytest.mark.parametrize("el", ELEMS)
def test_reactions_balance_applied_loads(el):
    m = fm.rectangle(4.0, 1.0, 8, 2, el)
    model = fs.Solid2D(m, MAT)
    f = model.traction_load(m.edges_where(lambda x: np.isclose(x[:, 0], 4.0)), (0.0, -3.0))
    f += model.body_force_load((0.0, -1.0))
    root = m.nodes_where(lambda x: np.isclose(x[:, 0], 0.0))
    bc = fs.Dirichlet().add(model.dofs(root, "x")).add(model.dofs(root, "y"))
    sol = model.solve(f, bc)
    total = f.reshape(-1, 2).sum(axis=0) + sol.reactions.sum(axis=0)
    assert np.allclose(total, 0.0, atol=1e-9)
    # moment equilibrium about the origin
    r = sol.reactions + f.reshape(-1, 2)
    mz = np.sum(m.nodes[:, 0] * r[:, 1] - m.nodes[:, 1] * r[:, 0])
    assert abs(mz) < 1e-9
    assert sol.strain_energy > 0


def test_plane_strain_equals_plane_stress_with_modified_constants():
    E, nu = 100.0, 0.3
    ps = fs.plane_strain(E, nu)
    eq = fs.plane_stress(E / (1 - nu**2), nu / (1 - nu))
    assert np.allclose(ps.D, eq.D)
    s = np.array([[1.0, 2.0, 0.5]])
    assert ps.sigma_zz(s)[0] == pytest.approx(0.9)
    assert ps.von_mises(s)[0] > 0


def test_von_mises_uniaxial_and_shear():
    mat = fs.plane_stress(1.0, 0.3)
    assert mat.von_mises(np.array([2.0, 0.0, 0.0])) == pytest.approx(2.0)
    assert mat.von_mises(np.array([0.0, 0.0, 1.0])) == pytest.approx(np.sqrt(3.0))


def test_unsupported_model_raises():
    m = fm.rectangle(1.0, 1.0, 2, 2, "Q4")
    model = fs.Solid2D(m, MAT)
    bc = fs.Dirichlet().add(model.dofs([0], "x"))  # only one dof fixed: mechanism
    with pytest.raises(fs.SingularStiffnessError):
        model.solve(np.ones(model.n_dofs), bc)


def test_conflicting_dirichlet_values_raise():
    bc = fs.Dirichlet().add([1, 2], 0.0)
    bc.add([2], 0.0)
    with pytest.raises(ValueError):
        bc.add([1], 1.0)


def test_nodal_stress_of_uniform_field_is_exact():
    m = fm.plate_with_hole(1.0, 3.0, n_arc=4, n_radial=4, element="Q8")
    model = fs.Solid2D(m, MAT)
    eps = np.array([1e-4, -3e-5, 2e-5])
    u = np.column_stack([eps[0] * m.nodes[:, 0] + eps[2] * m.nodes[:, 1], eps[1] * m.nodes[:, 1]])
    sol = fs.Solution(model, u.ravel(), np.zeros(model.n_dofs), np.zeros(model.n_dofs))
    assert np.allclose(sol.nodal_stress(), MAT.D @ eps, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("el", ["Q4", "Q8"])
def test_free_body_with_balanced_tractions_raises(el):
    """Only u_x is fixed, so rigid y-translation is free; an x-load does not excite it."""
    m = fm.rectangle(4.0, 1.0, 8, 2, el)
    model = fs.Solid2D(m, MAT)
    f = model.traction_load(m.edges_where(lambda x: np.isclose(x[:, 0], 4.0)), (1.0, 0.0))
    bc = fs.Dirichlet().add(model.dofs(m.nodes_where(lambda x: np.isclose(x[:, 0], 0.0)), "x"))
    with pytest.raises(fs.SingularStiffnessError):
        model.solve(f, bc)


# ---- singularity checks: ill-conditioned but well-posed systems must solve, mechanisms must not
# Plane strain near nu = 0.5 (cantilever, nx x ny cells): the relative residual of these reached
# 1e-6 although their normwise backward error is at round-off, and the old checks rejected them.
NEAR_INCOMPRESSIBLE = [("Q8", 200, 20, 0.4999), ("Q8", 40, 4, 0.49999), ("QM6", 80, 8, 0.499999)]


def _reduced(problem):
    """(K, K_ff, free dofs) of a cantilever problem, whose root nodes are fixed in x and y."""
    m, model = problem.mesh, problem.model
    root = m.nodes_where(lambda x: np.isclose(x[:, 0], 0.0))
    fixed = np.concatenate([model.dofs(root, "x"), model.dofs(root, "y")])
    free = np.setdiff1d(np.arange(model.n_dofs), fixed)
    K = model.stiffness().tocsr()
    return K, K[free][:, free].tocsc(), free


@pytest.mark.parametrize("clamp", ["exact", "full"])
@pytest.mark.parametrize("el,nx,ny,nu", NEAR_INCOMPRESSIBLE)
def test_near_incompressible_plane_strain_solves(el, nx, ny, nu, clamp):
    mat = fs.plane_strain(problems.E_REF, nu)
    pr = problems.cantilever(el, ny, nx=nx, material=mat, clamp=clamp)
    sol = pr.solution
    K, Kff, free = _reduced(pr)
    assert solver.condition_estimate(Kff, splu(Kff)) < 0.01 * solver.MAX_CONDITION
    # the free equations hold to round-off relative to ||K|| ||u||
    u = sol.u_flat
    residual = np.abs((K @ u - sol.load)[free]).max()
    assert residual < 1e-14 * abs(K).sum(axis=1).max() * np.abs(u).max()


def test_plane_strain_at_nu_0_4999999_solves():
    """Condition number about 3e13: the old random-vector probe rejected it, but the system is
    well-posed and the condition estimate stays an order of magnitude below the limit."""
    mat = fs.plane_strain(problems.E_REF, 0.4999999)
    pr = problems.cantilever("Q8", 8, nx=80, material=mat)
    _, Kff, _ = _reduced(pr)
    assert 1e13 < solver.condition_estimate(Kff, splu(Kff)) < 0.1 * solver.MAX_CONDITION


@pytest.mark.parametrize("el", ["Q8", "QM6"])
def test_near_incompressible_free_body_still_raises(el):
    """A real mechanism at nu = 0.499999: only u_x fixed at the root, so the bar can slide in y."""
    mat = fs.plane_strain(problems.E_REF, 0.499999)
    m = fm.rectangle(8.0, 1.0, 80, 8, el, origin=(0.0, -0.5))
    model = fs.Solid2D(m, mat)
    f = model.traction_load(m.edges_where(lambda x: np.isclose(x[:, 0], 8.0)), (1.0, 0.0))
    bc = fs.Dirichlet().add(model.dofs(m.nodes_where(lambda x: np.isclose(x[:, 0], 0.0)), "x"))
    with pytest.raises(fs.SingularStiffnessError, match="condition number estimate"):
        model.solve(f, bc)


def test_collinear_truss_whose_zero_pivot_is_lost_to_round_off_raises():
    """Two collinear bars, rotated so that the zero transverse stiffness of the middle node is
    not exactly zero in floating point: the LU factorises, the condition estimate catches it."""
    c, s = np.cos(0.3), np.sin(0.3)
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]) @ np.array([[c, -s], [s, c]]).T
    truss = fs.Truss(nodes, [[0, 1], [1, 2]], 1.0, 1.0)
    with pytest.raises(fs.SingularStiffnessError, match="condition number estimate"):
        truss.solve({1: (-s, c)}, {0: (True, True), 2: (True, True)})


def test_condition_estimate_against_the_exact_condition_number():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((30, 30))
    K = sp.csc_matrix(a @ a.T + 30 * np.eye(30))
    est = solver.condition_estimate(K, splu(K))
    exact = np.linalg.cond(K.toarray(), 1)
    assert exact / 3 <= est <= exact * (1 + 1e-12)  # a lower bound, within a small factor
    assert solver.condition_estimate(K, splu(K)) == est  # deterministic


def test_backward_error_is_round_off_for_an_lu_solve_and_large_for_a_wrong_one():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((40, 40))
    K = sp.csc_matrix(a @ a.T + np.eye(40))
    b = rng.standard_normal(40)
    u = splu(K).solve(b)
    assert solver.backward_error(K, u, b) < 1e-15
    assert solver.backward_error(K, u * (1 + 1e-6), b) > 1e-8
    assert solver.backward_error(K, np.zeros(40), np.zeros(40)) == 0.0


def test_a_solve_that_is_not_backward_stable_raises(monkeypatch):
    """The backward-error check is the last line: a broken factorisation must not pass."""

    class Noisy:
        def __init__(self, lu):
            self.lu = lu

        def solve(self, b, trans="N"):
            return self.lu.solve(b, trans=trans) * (1 + 1e-6)

    monkeypatch.setattr(solver, "splu", lambda A: Noisy(splu(A)))
    m = fm.rectangle(4.0, 1.0, 8, 2, "Q4")
    model = fs.Solid2D(m, MAT)
    f = model.traction_load(m.edges_where(lambda x: np.isclose(x[:, 0], 4.0)), (0.0, 1.0))
    root = m.nodes_where(lambda x: np.isclose(x[:, 0], 0.0))
    bc = fs.Dirichlet().add(model.dofs(root, "x")).add(model.dofs(root, "y"))
    with pytest.raises(fs.SingularStiffnessError, match="not backward stable"):
        model.solve(f, bc)


@pytest.mark.parametrize("thickness", [1.0, 2.5])
def test_uniform_bar_displacement_energy_and_norms(thickness):
    E, nu = 1000.0, 0.3
    mat = fs.plane_stress(E, nu, thickness=thickness)
    m = fm.rectangle(2.0, 1.0, 4, 2, "Q4")
    model = fs.Solid2D(m, mat)
    f = model.traction_load(m.edges_where(lambda x: np.isclose(x[:, 0], 2.0)), (1.0, 0.0))
    bc = fs.Dirichlet().add(model.dofs(m.nodes_where(lambda x: np.isclose(x[:, 0], 0.0)), "x"))
    bc.add(model.dofs([0], "y"))
    sol = model.solve(f, bc)
    assert sol.displacement[:, 0].max() == pytest.approx(2.0 / E, rel=1e-10)
    assert sol.strain_energy == pytest.approx(0.5 * (2.0 * 1.0 * thickness) / E, rel=1e-10)
    stress = lambda x: np.tile([1.0, 0.0, 0.0], (len(x), 1))  # noqa: E731
    disp = lambda x: np.column_stack([x[:, 0] / E, -nu * x[:, 1] / E])  # noqa: E731
    e, ref = sol.energy_error(stress)
    assert e < 1e-10 * ref
    assert ref**2 == pytest.approx(2.0 * sol.strain_energy, rel=1e-10)
    l2, l2ref = sol.l2_error(disp)
    # closed form: int (x/E)^2 + (nu y/E)^2 over [0,2] x [-0, 1]
    assert l2ref**2 == pytest.approx((8.0 / 3.0 + nu**2 * 2.0 / 3.0) / E**2, rel=1e-10)


def test_material_change_invalidates_cached_stiffness():
    m = fm.rectangle(1.0, 1.0, 2, 2, "Q4")
    model = fs.Solid2D(m, fs.plane_stress(1000.0, 0.3))
    k1 = model.stiffness().diagonal().copy()
    model.material = fs.plane_stress(2000.0, 0.3)
    assert model.stiffness().diagonal() == pytest.approx(2.0 * k1)


@pytest.mark.parametrize("el", ["QM6", "Q9"])
def test_patch_tests_of_the_added_elements(el):
    """The validation-table patch tests (prescribed displacements and edge tractions) for QM6, Q9."""
    from femsolver.benchmarks import patch_tests, traction_patch_tests

    checks = patch_tests((el,)) + traction_patch_tests((el,))
    assert len(checks) == 3
    for c in checks:
        assert c.passed and c.error < 1e-12, c.case


def test_qm6_bends_exactly_on_rectangles():
    """Incompatible modes add the bending modes Q4 lacks: pure bending of rectangles is exact."""
    m = fm.rectangle(4.0, 1.0, 4, 1, "QM6")
    mat = fs.plane_stress(1000.0, 0.3)
    model = fs.Solid2D(m, mat)
    f = model.traction_load(
        m.edges_where(lambda x: np.isclose(x[:, 0], 4.0)),
        lambda x, n: np.column_stack([x[:, 1] - 0.5, np.zeros(len(x))]),
    )
    root = m.nodes_where(lambda x: np.isclose(x[:, 0], 0.0))
    bc = fs.Dirichlet().add(model.dofs(root, "x")).add(model.dofs(root[:1], "y"))
    sol = model.solve(f, bc)
    # sigma_xx = y - 1/2 on [0, 4] x [0, 1]: v at x = 4 is -M L^2 / (2 E I) with M / I = -1
    tip = m.nodes_where(lambda x: np.isclose(x[:, 0], 4.0) & np.isclose(x[:, 1], 0.5))
    assert sol.displacement[tip, 1] - sol.displacement[root[0], 1] == pytest.approx(
        -16.0 / (2 * 1000.0), rel=1e-10
    )
    stress = lambda x: np.column_stack([x[:, 1] - 0.5, 0 * x[:, 0], 0 * x[:, 0]])  # noqa: E731
    e, ref = sol.energy_error(stress)
    assert e < 1e-10 * ref
    q4 = fs.Solid2D(fm.rectangle(4.0, 1.0, 4, 1, "Q4"), mat).solve(f, bc)
    assert q4.energy_error(stress)[0] > 0.1 * ref  # Q4 locks in the same test


def test_qm6_mode_recovery_matches_the_uncondensed_solve():
    """Strains from the condensed QM6 equal those of the full (nodes + modes) system."""
    m = fm.trapezoidal_rectangle(2.0, 1.0, 2, 2, "QM6")
    mat = fs.plane_stress(1000.0, 0.3)
    model = fs.Solid2D(m, mat)
    rule = m.element.stiffness_rule
    from femsolver.solid2d import geometry, strain_matrix

    g = geometry(m, rule)
    B, G = strain_matrix(g.dNdx), model._mode_strains(g, rule)
    BG = np.concatenate([B, G], axis=-1)
    scale = g.detJ * g.weights * mat.thickness
    Ke = np.einsum("mgki,kl,mglj,mg->mij", BG, mat.D, BG, scale)
    n, nm = model.n_dofs, 4 * m.n_cells
    dofs = np.hstack([model.cell_dofs, n + np.arange(nm).reshape(-1, 4)])
    K = fs.assemble_matrix(n + nm, dofs, Ke).toarray()
    f = np.zeros(n + nm)
    right = m.nodes_where(lambda x: np.isclose(x[:, 0], 2.0))
    f[2 * right + 1] = -1.0
    root = m.nodes_where(lambda x: np.isclose(x[:, 0], 0.0))
    free = np.setdiff1d(np.arange(n + nm), np.hstack([2 * root, 2 * root + 1]))
    u = np.zeros(n + nm)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
    bc = fs.Dirichlet().add(model.dofs(root, "x")).add(model.dofs(root, "y"))
    sol = model.solve(f[:n], bc)
    assert np.allclose(sol.u_flat, u[:n], rtol=1e-10, atol=1e-14)
    _, eps = model.strain_at(rule, sol.u_flat)
    full = np.einsum("mgki,mi->mgk", BG, u[dofs])
    assert np.allclose(eps, full, rtol=1e-9, atol=1e-14)
