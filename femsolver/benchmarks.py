"""Validation cases: each compares one computed quantity with a closed-form value.

Every case returns :class:`Check` records with the tolerance it must meet. The
pytest suite asserts them, and ``examples/run_validation.py`` writes the same
records to ``results/validation.json`` for the README table.

Tolerances follow what the discretisation can deliver. Continuum rows are
regression guards set at about 2 to 3 times the error the stated mesh produces;
the accuracy evidence is the convergence study, not these tolerances:
* frames and trusses are nodally exact (Hermite cubics, consistent loads), so
  they are checked to round-off level;
* the patch test must be passed to round-off by any convergent element;
* continuum problems with curved boundaries or stress concentrations are
  checked at the accuracy the stated mesh reaches, with that margin.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

from . import problems
from .elements.frame import DistributedLoad, Frame2D, PointLoad
from .elements.truss import Truss
from .materials import plane_stress
from .mesh import patch_mesh
from .solid2d import Solid2D
from .solver import Dirichlet


@dataclass
class Check:
    case: str
    quantity: str
    computed: float
    reference: float
    tolerance: float
    error_kind: str = "relative"  # "relative" to |reference|, or "scaled" by a stated scale
    scale: float | None = None
    mesh: str = ""

    @property
    def error(self) -> float:
        denom = abs(self.reference) if self.error_kind == "relative" else float(self.scale)
        return abs(self.computed - self.reference) / denom

    @property
    def passed(self) -> bool:
        return self.error <= self.tolerance

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("computed", "reference", "tolerance"):
            d[k] = float(d[k])
        d["scale"] = None if self.scale is None else float(self.scale)
        d["error"] = float(self.error)
        d["passed"] = bool(self.passed)
        return d


# ----------------------------------------------------------------- trusses --
def pratt_truss() -> list[Check]:
    """4-panel Pratt truss, loads P at the three inner bottom joints, method of joints."""
    a, h, P = problems.PRATT_PANEL, problems.PRATT_HEIGHT, problems.PRATT_LOAD
    d = np.hypot(a, h)
    L0 = 0  # pinned support
    _, res = problems.pratt_truss()
    # Method of joints, member order of problems.pratt_truss; joints L0, L1, U1, L2
    # in turn (symmetry gives the rest).
    exact = np.array(
        [
            1.5 * P * a / h,
            1.5 * P * a / h,
            1.5 * P * a / h,
            1.5 * P * a / h,
            -2 * P * a / h,
            -2 * P * a / h,
            -1.5 * P * d / h,
            -1.5 * P * d / h,
            P,
            0.0,
            P,
            0.5 * P * d / h,
            0.5 * P * d / h,
        ]
    )
    err = np.abs(res.axial_force - exact)
    k = int(np.argmax(err))
    return [
        Check(
            "Pratt truss (2D, determinate)",
            f"member forces, worst member #{k} [N]",
            float(res.axial_force[k]),
            float(exact[k]),
            1e-9,
            "scaled",
            P,
            "13 bars",
        ),
        Check(
            "Pratt truss (2D, determinate)",
            "vertical reaction at L0 [N]",
            float(res.reactions[L0, 1]),
            1.5 * P,
            1e-12,
            mesh="13 bars",
        ),
    ]


def tripod_3d() -> list[Check]:
    """Three bars meeting at an apex, oblique load; joint equilibrium solved directly."""
    R, h = 2.0, 3.0
    ang = np.deg2rad([90.0, 210.0, 330.0])
    base = np.column_stack([R * np.cos(ang), R * np.sin(ang), np.zeros(3)])
    apex = np.array([[0.3, -0.2, h]])
    nodes = np.vstack([base, apex])
    members = np.array([[0, 3], [1, 3], [2, 3]])
    F = np.array([1.5, -2.0, -12.0])
    truss = Truss(nodes, members, E=70e9, A=5e-4)
    res = truss.solve({3: F}, {i: (True, True, True) for i in range(3)})
    # Method of joints at the apex: sum_k N_k e_k + F = 0, e_k from apex towards base k.
    e = base - apex
    e /= np.linalg.norm(e, axis=1)[:, None]
    exact = np.linalg.solve(e.T, -F)
    err = np.abs(res.axial_force - exact)
    k = int(np.argmax(err))
    return [
        Check(
            "Tripod (3D, determinate)",
            f"member forces, worst member #{k} [N]",
            float(res.axial_force[k]),
            float(exact[k]),
            1e-9,
            "scaled",
            float(np.linalg.norm(F)),
            "3 bars",
        )
    ]


# ------------------------------------------------------------------- beams --
_E, _I, _A = 210e9, 8.0e-6, 5.0e-3


def _beam(n_el: int, L: float) -> Frame2D:
    x = np.linspace(0.0, L, n_el + 1)
    nodes = np.column_stack([x, np.zeros_like(x)])
    members = np.column_stack([np.arange(n_el), np.arange(1, n_el + 1)])
    return Frame2D(nodes, members, _E, _A, _I)


def cantilever_beam() -> list[Check]:
    L, P, n = 3.0, 5e3, 4
    fr = _beam(n, L)
    res = fr.solve({n: (0.0, -P, 0.0)}, {0: (True, True, True)})
    tag = f"{n} beam elements"
    return [
        Check(
            "Cantilever, tip load",
            "tip deflection [m]",
            -res.displacement[n, 1],
            P * L**3 / (3 * _E * _I),
            1e-10,
            mesh=tag,
        ),
        Check(
            "Cantilever, tip load",
            "tip slope [rad]",
            -res.displacement[n, 2],
            P * L**2 / (2 * _E * _I),
            1e-10,
            mesh=tag,
        ),
        Check(
            "Cantilever, tip load", "root moment [N m]", res.reactions[0, 2], P * L, 1e-10, mesh=tag
        ),
    ]


def simply_supported_udl() -> list[Check]:
    L, w, n = 6.0, 4e3, 4
    fr = _beam(n, L)
    loads = [DistributedLoad(e, (0.0, -w)) for e in range(n)]
    res = fr.solve({}, {0: (True, True, False), n: (False, True, False)}, loads)
    mid = n // 2
    M_mid = res.internal_forces(mid, 3)["M"][0]
    tag = f"{n} beam elements"
    return [
        Check(
            "Simply supported, UDL",
            "midspan deflection [m]",
            -res.displacement[mid, 1],
            5 * w * L**4 / (384 * _E * _I),
            1e-10,
            mesh=tag,
        ),
        Check(
            "Simply supported, UDL", "midspan moment [N m]", M_mid, w * L**2 / 8, 1e-10, mesh=tag
        ),
        Check(
            "Simply supported, UDL",
            "end slope [rad]",
            -res.displacement[0, 2],
            w * L**3 / (24 * _E * _I),
            1e-10,
            mesh=tag,
        ),
    ]


def fixed_fixed_beams() -> list[Check]:
    L, w, n = 5.0, 3e3, 4
    fr = _beam(n, L)
    clamp = {0: (True, True, True), n: (True, True, True)}
    res = fr.solve({}, clamp, [DistributedLoad(e, (0.0, -w)) for e in range(n)])
    tag = f"{n} beam elements"
    checks = [
        Check(
            "Fixed-fixed, UDL",
            "end moment [N m]",
            res.reactions[0, 2],
            w * L**2 / 12,
            1e-10,
            mesh=tag,
        ),
        Check(
            "Fixed-fixed, UDL",
            "midspan moment [N m]",
            res.internal_forces(n // 2, 3)["M"][0],
            w * L**2 / 24,
            1e-10,
            mesh=tag,
        ),
        Check(
            "Fixed-fixed, UDL",
            "midspan deflection [m]",
            -res.displacement[n // 2, 1],
            w * L**4 / (384 * _E * _I),
            1e-10,
            mesh=tag,
        ),
    ]
    # Off-centre point load on a single element: exact fixed-end moments Pab^2/L^2, Pa^2b/L^2.
    P, a = 8e3, 1.5
    b = L - a
    one = _beam(1, L)
    r1 = one.solve({}, {0: (True, True, True), 1: (True, True, True)}, [PointLoad(0, a, (0.0, -P))])
    checks += [
        Check(
            "Fixed-fixed, point load at a = 0.3L",
            "moment at A [N m]",
            r1.reactions[0, 2],
            P * a * b**2 / L**2,
            1e-10,
            mesh="1 beam element",
        ),
        Check(
            "Fixed-fixed, point load at a = 0.3L",
            "moment at B [N m]",
            -r1.reactions[1, 2],
            P * a**2 * b / L**2,
            1e-10,
            mesh="1 beam element",
        ),
    ]
    return checks


def propped_cantilever() -> list[Check]:
    L, w, n = 4.0, 2e3, 2
    fr = _beam(n, L)
    res = fr.solve(
        {},
        {0: (True, True, True), n: (False, True, False)},
        [DistributedLoad(e, (0.0, -w)) for e in range(n)],
    )
    tag = f"{n} beam elements"
    return [
        Check(
            "Propped cantilever, UDL",
            "prop reaction [N]",
            res.reactions[n, 1],
            3 * w * L / 8,
            1e-10,
            mesh=tag,
        ),
        Check(
            "Propped cantilever, UDL",
            "fixed-end moment [N m]",
            res.reactions[0, 2],
            w * L**2 / 8,
            1e-10,
            mesh=tag,
        ),
    ]


def inclined_cantilever() -> list[Check]:
    """Same cantilever rotated by 30 deg with the load normal to it: frame transformation check."""
    L, P, n = 3.0, 5e3, 3
    th = np.deg2rad(30.0)
    t = np.array([np.cos(th), np.sin(th)])
    nrm = np.array([-np.sin(th), np.cos(th)])
    x = np.linspace(0, L, n + 1)
    fr = Frame2D(np.outer(x, t), np.column_stack([np.arange(n), np.arange(1, n + 1)]), _E, _A, _I)
    res = fr.solve({n: (*(-P * nrm), 0.0)}, {0: (True, True, True)})
    defl = -res.displacement[n, :2] @ nrm
    return [
        Check(
            "Cantilever inclined at 30 deg",
            "deflection normal to axis [m]",
            float(defl),
            P * L**3 / (3 * _E * _I),
            1e-10,
            mesh=f"{n} beam elements",
        )
    ]


# ----------------------------------------------------------- patch tests --
def patch_tests(elements: tuple[str, ...] = ("T3", "Q4", "T6", "Q8")) -> list[Check]:
    """Linear displacement on the boundary of a distorted patch must give constant stress."""
    mat = plane_stress(1.0e6, 0.25)
    A = np.array([[1e-3, 2e-3], [-0.5e-3, 1.5e-3]])  # u = A x + c
    c = np.array([2e-4, -1e-4])
    eps = np.array([A[0, 0], A[1, 1], A[0, 1] + A[1, 0]])
    sig_exact = mat.D @ eps
    out = []
    for el in elements:
        mesh = patch_mesh(el)
        model = Solid2D(mesh, mat)
        bnodes = np.unique(mesh.boundary_edges())
        ub = mesh.nodes[bnodes] @ A.T + c
        bc = (
            Dirichlet()
            .add(model.dofs(bnodes, "x"), ub[:, 0])
            .add(model.dofs(bnodes, "y"), ub[:, 1])
        )
        sol = model.solve(np.zeros(model.n_dofs), bc)
        _, s = sol.gauss_stress()
        err = np.abs(s - sig_exact).max()
        u_err = np.abs(sol.displacement - (mesh.nodes @ A.T + c)).max()
        scale = np.abs(sig_exact).max()
        out.append(
            Check(
                f"Patch test {el}",
                "max stress error / max stress [-]",
                float(err / scale),
                0.0,
                1e-10,
                "scaled",
                1.0,
                f"{mesh.n_cells} cells",
            )
        )
        out.append(
            Check(
                f"Patch test {el}",
                "max nodal displacement error / max u [-]",
                float(u_err / np.abs(ub).max()),
                0.0,
                1e-10,
                "scaled",
                1.0,
                f"{mesh.n_cells} cells",
            )
        )
    return out


def traction_patch_tests(elements: tuple[str, ...] = ("T3", "Q4", "T6", "Q8")) -> list[Check]:
    """Constant stress applied as consistent edge tractions on the patch boundary.

    Only the three rigid-body motions are fixed (node 0 in x and y, the node
    farthest from it in x in y), so the solution is the constant-stress state
    to round-off. This exercises the edge-load path that the displacement-
    prescribed patch test does not.
    """
    mat = plane_stress(1.0e6, 0.25)
    sig = np.array([3.0e3, -1.0e3, 0.8e3])
    out = []
    for el in elements:
        mesh = patch_mesh(el)
        model = Solid2D(mesh, mat)

        def traction(x, n):
            return np.column_stack(
                [sig[0] * n[:, 0] + sig[2] * n[:, 1], sig[2] * n[:, 0] + sig[1] * n[:, 1]]
            )

        f = model.traction_load(mesh.boundary_edges(), traction)
        far = int(np.argmax(np.abs(mesh.nodes[:, 0] - mesh.nodes[0, 0])))
        bc = (
            Dirichlet()
            .add(model.dofs([0], "x"))
            .add(model.dofs([0], "y"))
            .add(model.dofs([far], "y"))
        )
        _, s = model.solve(f, bc).gauss_stress()
        out.append(
            Check(
                f"Patch test {el}, edge tractions",
                "max stress error / max stress [-]",
                float(np.abs(s - sig).max() / np.abs(sig).max()),
                0.0,
                1e-10,
                "scaled",
                1.0,
                f"{mesh.n_cells} cells",
            )
        )
    return out


# ----------------------------------------------- stiffness-dependent cases --
def portal_frame() -> list[Check]:
    """Fixed-base portal, axially rigid members, eave load H and roof UDL w.

    Reference by slope-deflection (equal EI, joints B and C rotate by thB and
    thC, both columns sway by D, chord rotation psi = D / h). Axial rigidity is
    imposed by scaling A, so the frame solution should match to the conditioning
    of that scaling.
    """
    h, L, H, w = 4.0, 6.0, 20e3, 15e3
    E, I = 210e9, 8356e-8
    k = E * I
    # unknowns thB, thC, D; equations: moment equilibrium at B and C, horizontal equilibrium
    # M_BA = 2k/h (2 thB - 3 psi), M_BC = 2k/L (2 thB + thC) - wL^2/12 (clockwise end moments;
    # the fixed-end moment of a downward UDL is anticlockwise at the left end)
    A_ = np.array(
        [
            [4 * k / h + 4 * k / L, 2 * k / L, -6 * k / h**2],
            [2 * k / L, 4 * k / h + 4 * k / L, -6 * k / h**2],
            [6 * k / h**2, 6 * k / h**2, -24 * k / h**3],
        ]
    )
    b = np.array([w * L**2 / 12, -w * L**2 / 12, -H])
    thB, thC, D = np.linalg.solve(A_, b)
    psi = D / h
    m_ab = 2 * k / h * (thB - 3 * psi)
    m_dc = 2 * k / h * (thC - 3 * psi)
    nodes = [[0, 0], [0, h], [L, h], [L, 0]]
    fr = Frame2D(nodes, [[0, 1], [1, 2], [2, 3]], E, 1e6 * 53.8e-4, I)
    res = fr.solve(
        {1: (H, 0.0, 0.0)},
        {0: (True, True, True), 3: (True, True, True)},
        [DistributedLoad(1, (0.0, -w), axes="global")],
    )
    tag = "3 beam elements, A x 1e6"
    name = "Portal frame, eave load and roof UDL (slope-deflection)"
    return [
        Check(name, "eave sway [m]", res.displacement[1, 0], D, 1.5e-7, mesh=tag),
        Check(name, "moment at left base [N m]", res.reactions[0, 2], -m_ab, 1.5e-7, mesh=tag),
        Check(name, "moment at right base [N m]", res.reactions[3, 2], -m_dc, 1.5e-7, mesh=tag),
    ]


def three_bar_truss() -> list[Check]:
    """Symmetric indeterminate three-bar truss with unequal areas under a vertical load.

    Compatibility gives F_vertical = P / (1 + 2 (A1 / A2) cos^3 a); the force
    depends on the stiffness ratio, which determinate trusses cannot test. The
    bars sit below the loaded apex, so they are in compression; the checks use
    the magnitude.
    """
    P, Lv, alpha = 10e3, 2.0, np.deg2rad(35.0)
    A1, A2 = 4e-4, 1e-3  # inclined bars, vertical bar
    t = Lv * np.tan(alpha)
    nodes = [[0, 0], [-t, -Lv], [0, -Lv], [t, -Lv]]
    truss = Truss(nodes, [[1, 0], [2, 0], [3, 0]], 200e9, [A1, A2, A1])
    res = truss.solve({0: (0.0, -P)}, {i: (True, True) for i in (1, 2, 3)})
    F2 = P / (1 + 2 * (A1 / A2) * np.cos(alpha) ** 3)
    F1 = (P - F2) / (2 * np.cos(alpha))
    name = "Three-bar truss (indeterminate, unequal areas)"
    return [
        Check(name, "vertical bar force [N]", -res.axial_force[1], F2, 1e-10, mesh="3 bars"),
        Check(name, "inclined bar force [N]", -res.axial_force[0], F1, 1e-10, mesh="3 bars"),
    ]


# ------------------------------------------------------- 2D continuum ----
def plane_stress_cantilever() -> list[Check]:
    out = []
    for el, ny, tol in (("Q8", 4, 3e-5), ("T6", 4, 3e-5), ("Q4", 8, 1.5e-2), ("T3", 16, 2e-2)):
        pr = problems.cantilever(el, ny)
        L = pr.exact.L
        tip = problems.node_at(pr.mesh, (L, 0.0))
        out.append(
            Check(
                "Plane-stress cantilever vs Timoshenko-Goodier",
                f"{el} tip deflection [-]",
                float(pr.solution.displacement[tip, 1]),
                pr.exact.tip_deflection(),
                tol,
                mesh=f"{el} {int(round(ny * pr.exact.L / pr.exact.D))} x {ny}",
            )
        )
    pr = problems.cantilever("Q8", 4, clamp="full")
    tip = problems.node_at(pr.mesh, (pr.exact.L, 0.0))
    out.append(
        Check(
            "Plane-stress cantilever, fully clamped root (reference: Timoshenko-Goodier support)",
            "Q8 tip deflection [-]",
            float(pr.solution.displacement[tip, 1]),
            pr.exact.tip_deflection(),
            3e-3,
            mesh="Q8 32 x 4",
        )
    )
    return out


def plate_with_hole_kirsch() -> list[Check]:
    """Finite square plate, W/a = 20, against the infinite-plate (Kirsch) values.

    The tolerance covers the finite-size effect: a mesh-converged run of this
    geometry gives Kt ~ 3.02 (see results/plate_with_hole.json), so a 2 %
    tolerance on Kt checks the model without pretending the plate is infinite.
    """
    out = []
    pr = problems.plate_uniform_tension("Q8", n_arc=24, n_radial=40, half_width=20.0)
    s = pr.solution.nodal_stress()
    top = problems.node_at(pr.mesh, (0.0, 1.0))
    side = problems.node_at(pr.mesh, (1.0, 0.0))
    tag = f"Q8, 24 x 40 per block ({pr.mesh.n_cells:,} cells)"
    out.append(
        Check(
            "Plate with hole, W/a = 20, uniform tension (reference: infinite plate)",
            "Kt = sxx(0, a) / s0 [-]",
            float(s[top, 0]),
            3.0,
            2e-2,
            mesh=tag,
        )
    )
    out.append(
        Check(
            "Plate with hole, W/a = 20, uniform tension (reference: infinite plate)",
            "syy(a, 0) / s0 [-]",
            float(s[side, 1]),
            -1.0,
            3e-2,
            mesh=tag,
        )
    )
    pr = problems.kirsch_exact_traction("Q8", 16)
    top = problems.node_at(pr.mesh, (0.0, 1.0))
    out.append(
        Check(
            "Plate with hole, Kirsch tractions on boundary",
            "Kt = sxx(0, a) / s0 [-]",
            float(pr.solution.nodal_stress()[top, 0]),
            3.0,
            5e-3,
            mesh=f"Q8, 16 x 16 per block ({pr.mesh.n_cells} cells)",
        )
    )
    return out


def lame_cylinder() -> list[Check]:
    pr = problems.thick_cylinder("Q8", 16, 32)
    ex = pr.exact
    inner = problems.node_at(pr.mesh, (ex.a, 0.0))
    outer = problems.node_at(pr.mesh, (ex.b, 0.0))
    s = pr.solution.nodal_stress()
    u = pr.solution.displacement
    tag = "Q8 16 x 32, plane strain"
    return [
        Check(
            "Thick cylinder (Lamé), internal pressure",
            "u_r at r = a [-]",
            float(u[inner, 0]),
            float(ex.radial_displacement(ex.a)),
            1e-6,
            mesh=tag,
        ),
        Check(
            "Thick cylinder (Lamé), internal pressure",
            "u_r at r = b [-]",
            float(u[outer, 0]),
            float(ex.radial_displacement(ex.b)),
            1e-6,
            mesh=tag,
        ),
        Check(
            "Thick cylinder (Lamé), internal pressure",
            "hoop stress at r = a [-]",
            float(s[inner, 1]),
            float(ex.hoop_stress(ex.a)),
            3e-3,
            mesh=tag,
        ),
        Check(
            "Thick cylinder (Lamé), internal pressure",
            "radial stress at r = a [-]",
            float(s[inner, 0]),
            -ex.p,
            1e-2,
            mesh=tag,
        ),
    ]


CASES: dict[str, Callable[[], list[Check]]] = {
    "pratt_truss": pratt_truss,
    "tripod_3d": tripod_3d,
    "cantilever_beam": cantilever_beam,
    "simply_supported_udl": simply_supported_udl,
    "fixed_fixed_beams": fixed_fixed_beams,
    "propped_cantilever": propped_cantilever,
    "inclined_cantilever": inclined_cantilever,
    "patch_tests": patch_tests,
    "traction_patch_tests": traction_patch_tests,
    "portal_frame": portal_frame,
    "three_bar_truss": three_bar_truss,
    "plane_stress_cantilever": plane_stress_cantilever,
    "plate_with_hole_kirsch": plate_with_hole_kirsch,
    "lame_cylinder": lame_cylinder,
}


def run_all() -> list[Check]:
    return [c for fn in CASES.values() for c in fn()]
