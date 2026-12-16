"""Set-ups of the 2D reference problems used by the tests, examples and convergence study.

Keeping them here means the README numbers, the figures and the pytest
assertions all come from one definition of each problem.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .analytical import Kirsch, Lame, TimoshenkoCantilever
from .elements.truss import Truss, TrussResult
from .materials import Elastic2D, plane_strain, plane_stress
from .mesh import (
    Mesh,
    annulus_sector,
    plate_with_hole,
    rectangle,
    to_quadratic,
    trapezoidal_rectangle,
)
from .solid2d import Solid2D, Solution
from .solver import Dirichlet

# Dimensionless reference data: only ratios matter for the comparisons.
E_REF = 1000.0
NU_REF = 0.3


def _on(value: float, axis: int):
    return lambda x: np.isclose(x[:, axis], value, atol=1e-9 * max(1.0, abs(value)))


# 4-panel Pratt truss: panel length, height [m] and load at each inner bottom joint [N].
PRATT_PANEL, PRATT_HEIGHT, PRATT_LOAD = 3.0, 4.0, 10e3


def pratt_truss() -> tuple[Truss, TrussResult]:
    """Pratt truss pinned at L0, on a roller at L4, PRATT_LOAD down at L1, L2 and L3.

    Nodes are L0..L4 (bottom chord, indices 0-4) then U1..U3 (top chord, 5-7).
    The truss is statically determinate, so the member forces do not depend on
    the section; E and A only set the size of the displacements.
    """
    a, h, P = PRATT_PANEL, PRATT_HEIGHT, PRATT_LOAD
    nodes = np.array(
        [[0, 0], [a, 0], [2 * a, 0], [3 * a, 0], [4 * a, 0], [a, h], [2 * a, h], [3 * a, h]],
        dtype=float,
    )
    L0, L1, L2, L3, L4, U1, U2, U3 = range(8)
    members = np.array(
        [
            [L0, L1],
            [L1, L2],
            [L2, L3],
            [L3, L4],  # bottom chord
            [U1, U2],
            [U2, U3],  # top chord
            [L0, U1],
            [U3, L4],  # end posts
            [L1, U1],
            [L2, U2],
            [L3, U3],  # verticals
            [U1, L2],
            [U3, L2],  # diagonals
        ]
    )
    truss = Truss(nodes, members, E=200e9, A=1e-3)
    res = truss.solve(
        {L1: (0, -P), L2: (0, -P), L3: (0, -P)}, {L0: (True, True), L4: (False, True)}
    )
    return truss, res


@dataclass
class Problem:
    mesh: Mesh
    model: Solid2D
    solution: Solution
    exact: object


def cantilever(
    element: str,
    ny: int,
    L: float = 8.0,
    D: float = 1.0,
    P: float = 1.0,
    material: Elastic2D | None = None,
    clamp: str = "exact",
    nx: int | None = None,
    trapezoid_offset: float = 0.0,
) -> Problem:
    """Plane-stress cantilever with parabolic end shear (Timoshenko & Goodier).

    ``clamp='exact'`` prescribes the analytical displacements on x = 0, which
    makes the FE problem have the elasticity solution as its exact solution
    (used for convergence rates). ``clamp='full'`` fixes every root node, the
    usual engineering idealisation, which differs from the analytical support
    condition near the root only. ``nx`` overrides the default square-cell
    count ``ny L / D`` (used to make elongated elements). ``trapezoid_offset``
    > 0 uses ``mesh.trapezoidal_rectangle`` with that offset, so that every
    cell is a trapezoid instead of a rectangle.
    """
    mat = material or plane_stress(E_REF, NU_REF)
    ex = TimoshenkoCantilever(P, L, D, mat)
    nx = int(round(ny * L / D)) if nx is None else nx
    origin = (0.0, -0.5 * D)
    if trapezoid_offset > 0:
        mesh = trapezoidal_rectangle(L, D, nx, ny, element, origin, trapezoid_offset)
    else:
        mesh = rectangle(L, D, nx, ny, element, origin=origin)
    model = Solid2D(mesh, mat)
    f = model.traction_load(mesh.edges_where(_on(L, 0)), model.stress_traction(ex.stress))
    root = mesh.nodes_where(_on(0.0, 0))
    bc = Dirichlet()
    if clamp == "exact":
        u0 = ex.displacement(mesh.nodes[root])
        bc.add(model.dofs(root, "x"), u0[:, 0]).add(model.dofs(root, "y"), u0[:, 1])
    elif clamp == "full":
        bc.add(model.dofs(root, "x")).add(model.dofs(root, "y"))
    else:
        raise ValueError("clamp must be 'exact' or 'full'")
    return Problem(mesh, model, model.solve(f, bc), ex)


def _symmetry_bc(model: Solid2D) -> Dirichlet:
    mesh = model.mesh
    bc = Dirichlet()
    bc.add(model.dofs(mesh.nodes_where(_on(0.0, 0)), "x"))
    bc.add(model.dofs(mesh.nodes_where(_on(0.0, 1)), "y"))
    return bc


def _quad_mesh(build, element: str, straight_sided: bool) -> Mesh:
    """``build(element)``; with ``straight_sided`` a quadratic mesh gets chord mid-side nodes."""
    if not straight_sided:
        return build(element)
    return to_quadratic(build({"T6": "T3", "Q8": "Q4", "Q9": "Q4"}[element]), element)


def kirsch_exact_traction(
    element: str,
    n: int,
    a: float = 1.0,
    b: float = 5.0,
    radial_ratio: float = 4.0,
    straight_sided: bool = False,
) -> Problem:
    """Quarter plate [0, b]^2 with a hole; Kirsch tractions on the outer edges.

    Applying the infinite-plate tractions on a finite boundary makes Kirsch's
    field the exact solution of the discrete problem's continuum counterpart,
    so the error can be measured without any finite-width effect.
    ``straight_sided`` puts the T6/Q8 mid-side nodes on the chords instead of
    the hole arc (a control for the effect of isoparametric curved edges).
    """
    mat = plane_stress(E_REF, NU_REF)
    ex = Kirsch(1.0, a, mat)
    mesh = _quad_mesh(
        lambda el: plate_with_hole(
            a, b, n_arc=n, n_radial=n, element=el, radial_ratio=radial_ratio
        ),
        element,
        straight_sided,
    )
    model = Solid2D(mesh, mat)
    outer = mesh.edges_where(lambda x: np.isclose(x[:, 0], b) | np.isclose(x[:, 1], b))
    f = model.traction_load(outer, model.stress_traction(ex.stress))
    return Problem(mesh, model, model.solve(f, _symmetry_bc(model)), ex)


def plate_uniform_tension(
    element: str,
    n_arc: int,
    n_radial: int,
    a: float = 1.0,
    half_width: float = 10.0,
    s0: float = 1.0,
    radial_ratio: float | None = None,
    half_length: float | None = None,
) -> Problem:
    """Finite plate with a central hole under uniform remote tension s0 along x.

    The plate is 2W wide (y) and 2 ``half_length`` long (x, the loaded direction);
    ``half_length`` defaults to W, a square plate. Kirsch's value Kt = 3 is
    approached as a/W -> 0 and the length goes to infinity.
    """
    mat = plane_stress(E_REF, NU_REF)
    ex = Kirsch(s0, a, mat)
    W = half_width
    Lx = W if half_length is None else half_length
    mesh = plate_with_hole(
        a, Lx, W, n_arc=n_arc, n_radial=n_radial, element=element, radial_ratio=radial_ratio
    )
    model = Solid2D(mesh, mat)
    f = model.traction_load(mesh.edges_where(_on(Lx, 0)), (s0, 0.0))
    return Problem(mesh, model, model.solve(f, _symmetry_bc(model)), ex)


def thick_cylinder(
    element: str,
    n_r: int,
    n_theta: int,
    a: float = 1.0,
    b: float = 2.0,
    p: float = 1.0,
    nu: float = NU_REF,
    straight_sided: bool = False,
) -> Problem:
    """Quarter of a plane-strain thick-walled cylinder under internal pressure (Lamé)."""
    mat = plane_strain(E_REF, nu)
    ex = Lame(p, a, b, mat)
    mesh = _quad_mesh(lambda el: annulus_sector(a, b, n_r, n_theta, el), element, straight_sided)
    model = Solid2D(mesh, mat)
    # Straight-sided mid-side nodes sit slightly inside r = a, so select the wall edges by
    # a band a quarter of an element deep rather than by r == a.
    band = a + 0.25 * (b - a) / n_r
    inner = mesh.edges_where(lambda x: np.hypot(x[:, 0], x[:, 1]) <= band)
    f = model.pressure_load(inner, p)
    return Problem(mesh, model, model.solve(f, _symmetry_bc(model)), ex)


def node_at(mesh: Mesh, point: tuple[float, float], tol: float = 1e-8) -> int:
    d = np.linalg.norm(mesh.nodes - np.asarray(point), axis=1)
    i = int(np.argmin(d))
    if d[i] > tol:
        raise ValueError(f"no node at {point}")
    return i
