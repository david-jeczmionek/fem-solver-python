"""Superconvergent patch recovery (SPR) and the Zienkiewicz-Zhu error estimator.

Zienkiewicz and Zhu (1992): around every interior vertex, a complete
polynomial of the element's degree p is fitted by least squares to the
stresses at the superconvergent sampling points of the cells that share the
vertex (the patch). The patch polynomial is evaluated at every node of the
patch, and nodes that belong to several patches take the mean. Boundary
nodes therefore get their values from the patches of nearby interior
vertices. A node that no interior patch reaches (a domain corner of some
triangle meshes) gets its own patch, grown ring by ring until the fit is
determined.

The recovered nodal stresses sigma* are interpolated with the element's
shape functions, and the estimate of the energy-norm error is

    eta^2 = sum over cells of int (sigma* - sigma_h) . C (sigma* - sigma_h) t dA.

Its effectivity index eta / ||u - u_h||_E tends to 1 when sigma* converges
faster than sigma_h.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .elements import ElementType
from .quadrature import Rule, gauss_square, gauss_triangle
from .solid2d import Solution, default_error_rule, geometry


def sampling_rule(et: ElementType) -> Rule:
    """Superconvergent stress points: Gauss p x p on quads, centroid / 3 points on triangles."""
    if et.family == "quad":
        return gauss_square(et.order)
    return gauss_triangle(1 if et.order == 1 else 2)


def _basis(x: np.ndarray, degree: int) -> np.ndarray:
    cols = [np.ones(x.shape[0])]
    for d in range(1, degree + 1):
        cols += [x[:, 0] ** (d - k) * x[:, 1] ** k for k in range(d + 1)]
    return np.column_stack(cols)


class _Patches:
    def __init__(self, solution: Solution):
        mesh = solution.model.mesh
        et = mesh.element
        self.mesh, self.degree = mesh, et.order
        self.n_basis = (et.order + 1) * (et.order + 2) // 2
        self.x, self.s = solution.stress_at(sampling_rule(et))  # (m, g, 2), (m, g, 3)
        m, nen = mesh.cells.shape
        self.node_cells = sp.csr_matrix(
            (np.ones(m * nen), (mesh.cells.ravel(), np.repeat(np.arange(m), nen))),
            shape=(mesh.n_nodes, m),
        )

    def fit(self, cells: np.ndarray):
        """Patch polynomial through the sampling points of ``cells``; None if under-determined."""
        pts = self.x[cells].reshape(-1, 2)
        if pts.shape[0] < self.n_basis:
            return None
        centre = pts.mean(axis=0)
        scale = float(np.ptp(pts, axis=0).max()) or 1.0
        P = _basis((pts - centre) / scale, self.degree)
        if np.linalg.matrix_rank(P) < self.n_basis:
            return None
        coef = np.linalg.lstsq(P, self.s[cells].reshape(-1, 3), rcond=None)[0]
        return lambda y: _basis((y - centre) / scale, self.degree) @ coef

    def cells_of(self, nodes: np.ndarray) -> np.ndarray:
        return np.unique(self.node_cells[nodes].indices)


def recover_stress(solution: Solution) -> np.ndarray:
    """SPR nodal stresses (n_nodes, 3)."""
    pa = _Patches(solution)
    mesh = pa.mesh
    nc = mesh.element.n_corners
    vertices = np.unique(mesh.cells[:, :nc])
    interior = np.setdiff1d(vertices, mesh.boundary_edges()[:, :2])
    acc = np.zeros((mesh.n_nodes, 3))
    cnt = np.zeros(mesh.n_nodes)
    for v in interior:
        cells = pa.cells_of(np.array([v]))
        poly = pa.fit(cells)
        if poly is None:
            continue
        nodes = np.unique(mesh.cells[cells])
        acc[nodes] += poly(mesh.nodes[nodes])
        cnt[nodes] += 1.0
    for v in np.flatnonzero(cnt == 0):
        cells = pa.cells_of(np.array([v]))
        while (poly := pa.fit(cells)) is None:
            grown = pa.cells_of(np.unique(mesh.cells[cells]))
            if grown.size == cells.size:
                raise ValueError("mesh too small for patch recovery")
            cells = grown
        acc[v] = poly(mesh.nodes[[v]])[0]
        cnt[v] = 1.0
    return acc / cnt[:, None]


def zz_estimate(
    solution: Solution, recovered: np.ndarray | None = None, rule: Rule | None = None
) -> tuple[float, np.ndarray]:
    """(eta, eta per cell): energy norm of sigma* - sigma_h, globally and cell by cell."""
    model = solution.model
    mesh = model.mesh
    s_nodes = recover_stress(solution) if recovered is None else recovered
    rule = rule or default_error_rule(mesh.element)
    g, eps = model.strain_at(rule, solution.u_flat)
    diff = np.einsum("ga,mak->mgk", g.N, s_nodes[mesh.cells]) - eps @ model.material.D.T
    dV = g.detJ * g.weights * model.material.thickness
    eta_cell = np.sqrt(np.einsum("mgk,kl,mgl,mg->m", diff, model.material.compliance, diff, dV))
    return float(np.sqrt(np.sum(eta_cell**2))), eta_cell


def recovered_error(solution: Solution, exact_stress, recovered: np.ndarray | None = None) -> float:
    """Energy norm of sigma - sigma* (exact stress minus the interpolated recovered stress)."""
    model = solution.model
    mesh = model.mesh
    s_nodes = recover_stress(solution) if recovered is None else recovered
    g = geometry(mesh, default_error_rule(mesh.element))
    s_star = np.einsum("ga,mak->mgk", g.N, s_nodes[mesh.cells])
    e = np.asarray(exact_stress(g.x.reshape(-1, 2))).reshape(s_star.shape) - s_star
    dV = g.detJ * g.weights * model.material.thickness
    return float(np.sqrt(np.einsum("mgk,kl,mgl,mg->", e, model.material.compliance, e, dV)))
