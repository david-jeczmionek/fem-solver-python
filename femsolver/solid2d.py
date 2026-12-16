"""2D linear elasticity (plane stress / plane strain) with T3, Q4, QM6, T6, Q8 and Q9 elements.

All element-level work is vectorised over the cells of the mesh: for each
quadrature point the Jacobians, strain-displacement matrices and element
stiffness contributions of every cell are computed in one ``einsum``.

QM6 adds two incompatible modes per displacement component inside each cell.
Their strains use the Jacobian at the cell centre scaled by detJ(0)/detJ
(Taylor, Beresford and Wilson 1976), so that they integrate to zero and the
element passes the patch test on distorted meshes. The four mode amplitudes
are condensed out cell by cell; ``Solid2D.strain_at`` recovers them from the
nodal displacements, so stresses and error norms include them.

Degrees of freedom are interleaved per node: dof ``2*i`` is u_x of node i and
``2*i + 1`` is u_y.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .elements import ElementType, edge_shape, incompatible_dN
from .materials import Elastic2D
from .mesh import Mesh
from .quadrature import Rule, gauss_line
from .solver import Dirichlet, assemble_matrix, assemble_vector, solve_linear

VectorField = Callable[[np.ndarray], np.ndarray]


@dataclass
class Geometry:
    """Isoparametric quantities at a set of reference points, for every cell."""

    N: np.ndarray  # (g, nen)
    dNdx: np.ndarray  # (m, g, nen, 2)
    detJ: np.ndarray  # (m, g)
    x: np.ndarray  # (m, g, 2)
    weights: np.ndarray  # (g,)


def geometry(mesh: Mesh, rule: Rule) -> Geometry:
    pts, w = rule
    et = mesh.element
    N = et.N(pts)
    dN = et.dN(pts)  # (g, nen, 2)
    X = mesh.cell_coords()  # (m, nen, 2)
    J = np.einsum("mai,gaj->mgij", X, dN)
    detJ = np.linalg.det(J)
    if np.any(detJ <= 0):
        bad = np.unique(np.nonzero(detJ <= 0)[0])
        raise ValueError(f"non-positive Jacobian in {bad.size} cell(s), first: {bad[0]}")
    invJ = np.linalg.inv(J)
    dNdx = np.einsum("gaj,mgji->mgai", dN, invJ)
    x = np.einsum("ga,mai->mgi", N, X)
    return Geometry(N, dNdx, detJ, x, np.asarray(w))


def default_error_rule(et: ElementType) -> Rule:
    """Rule several orders above the element's, so integration error does not mask rates."""
    return et.rule(2 * et.order + 6)


def integrate(mesh: Mesh, f: Callable[[np.ndarray], np.ndarray], rule: Rule | None = None) -> float:
    """Integral of a scalar field f(x) over the mesh (no thickness factor)."""
    g = geometry(mesh, rule or default_error_rule(mesh.element))
    vals = np.asarray(f(g.x.reshape(-1, 2))).reshape(g.detJ.shape)
    return float(np.sum(vals * g.detJ * g.weights))


def strain_matrix(dNdx: np.ndarray) -> np.ndarray:
    """B such that (eps_xx, eps_yy, gamma_xy) = B @ u_e, for any leading batch shape."""
    shape = dNdx.shape[:-2]
    nen = dNdx.shape[-2]
    B = np.zeros(shape + (3, 2 * nen))
    B[..., 0, 0::2] = dNdx[..., 0]
    B[..., 1, 1::2] = dNdx[..., 1]
    B[..., 2, 0::2] = dNdx[..., 1]
    B[..., 2, 1::2] = dNdx[..., 0]
    return B


def _as_field(value: np.ndarray | VectorField | float, n_comp: int = 2) -> Callable:
    if callable(value):
        return value
    const = np.broadcast_to(np.asarray(value, dtype=float), (n_comp,))
    return lambda x, *args: np.broadcast_to(const, (x.shape[0], n_comp))


class Solid2D:
    """Static linear-elastic analysis of a 2D continuum."""

    def __init__(self, mesh: Mesh, material: Elastic2D):
        self.mesh = mesh
        self._K: sp.csr_matrix | None = None
        self._R: np.ndarray | None = None  # QM6: mode amplitudes = R @ u_e
        self._material = material
        nen = mesh.element.n_nodes
        self.cell_dofs = np.empty((mesh.n_cells, 2 * nen), dtype=np.int64)
        self.cell_dofs[:, 0::2] = 2 * mesh.cells
        self.cell_dofs[:, 1::2] = 2 * mesh.cells + 1

    @property
    def material(self) -> Elastic2D:
        return self._material

    @material.setter
    def material(self, value: Elastic2D) -> None:
        # The cached stiffness and mode recovery belong to the old material.
        self._material = value
        self._K = None
        self._R = None

    @property
    def n_dofs(self) -> int:
        return 2 * self.mesh.n_nodes

    @staticmethod
    def dofs(nodes: np.ndarray, component: int | str) -> np.ndarray:
        """Global dof numbers of ``component`` ('x'/0 or 'y'/1) at ``nodes``."""
        c = {"x": 0, "y": 1}.get(component, component)
        if c not in (0, 1):
            raise ValueError("component must be 'x', 'y', 0 or 1")
        return 2 * np.asarray(nodes, dtype=np.int64) + c

    # ----------------------------------------------------------- stiffness --
    def _mode_strains(self, g: Geometry, rule: Rule) -> np.ndarray:
        """Strain matrices (m, g, 3, 4) of the QM6 incompatible modes at the points of ``rule``."""
        centre = np.zeros((1, 2))
        J0 = np.einsum("mai,aj->mij", self.mesh.cell_coords(), self.mesh.element.dN(centre)[0])
        ratio = np.linalg.det(J0)[:, None] / g.detJ  # (m, g)
        dP = np.einsum("gkj,mji->mgki", incompatible_dN(rule[0]), np.linalg.inv(J0))
        return strain_matrix(dP * ratio[..., None, None])

    def element_stiffness(self) -> np.ndarray:
        rule = self.mesh.element.stiffness_rule
        g = geometry(self.mesh, rule)
        B = strain_matrix(g.dNdx)  # (m, g, 3, 2nen)
        scale = g.detJ * g.weights * self.material.thickness  # (m, g)
        D = self.material.D
        K = np.einsum("mgki,kl,mglj,mg->mij", B, D, B, scale, optimize=True)
        if not self.mesh.element.incompatible_modes:
            return K
        G = self._mode_strains(g, rule)
        Kua = np.einsum("mgki,kl,mglj,mg->mij", B, D, G, scale, optimize=True)
        Kaa = np.einsum("mgki,kl,mglj,mg->mij", G, D, G, scale, optimize=True)
        self._R = -np.linalg.solve(Kaa, np.swapaxes(Kua, 1, 2))  # (m, 4, 2nen)
        return K + Kua @ self._R

    def strain_at(self, rule: Rule, u_flat: np.ndarray) -> tuple[Geometry, np.ndarray]:
        """Geometry and strains (m, g, 3) at the points of ``rule`` for the dofs ``u_flat``."""
        g = geometry(self.mesh, rule)
        ue = np.asarray(u_flat)[self.cell_dofs]  # (m, 2nen)
        eps = np.einsum("mgki,mi->mgk", strain_matrix(g.dNdx), ue)
        if self.mesh.element.incompatible_modes:
            if self._R is None:
                self.element_stiffness()
            alpha = np.einsum("mij,mj->mi", self._R, ue)
            eps = eps + np.einsum("mgki,mi->mgk", self._mode_strains(g, rule), alpha)
        return g, eps

    def stiffness(self) -> sp.csr_matrix:
        if self._K is None:
            self._K = assemble_matrix(self.n_dofs, self.cell_dofs, self.element_stiffness())
        return self._K

    # --------------------------------------------------------------- loads --
    def body_force_load(self, b: np.ndarray | VectorField, rule: Rule | None = None) -> np.ndarray:
        """Consistent nodal forces of a body force b(x) [force / volume]: f_a = int N_a b t dA."""
        et = self.mesh.element
        g = geometry(self.mesh, rule or et.rule(2 * et.order + 2))
        bx = _as_field(b)(g.x.reshape(-1, 2)).reshape(g.x.shape)
        scale = g.detJ * g.weights * self.material.thickness
        fe = np.einsum("ga,mgi,mg->mai", g.N, bx, scale).reshape(self.mesh.n_cells, -1)
        return assemble_vector(self.n_dofs, self.cell_dofs, fe)

    def _edge_quadrature(self, edges: np.ndarray, n_gp: int):
        edges = np.asarray(edges, dtype=np.int64)
        s, w = gauss_line(n_gp)
        N, dN = edge_shape(edges.shape[1], s)  # (g, k)
        X = self.mesh.nodes[edges]  # (e, k, 2)
        x = np.einsum("gk,eki->egi", N, X)
        tang = np.einsum("gk,eki->egi", dN, X)
        jac = np.linalg.norm(tang, axis=2)  # (e, g)
        normal = np.stack([tang[..., 1], -tang[..., 0]], axis=-1) / jac[..., None]
        return edges, N, x, normal, jac * w

    def traction_load(
        self, edges: np.ndarray, traction: np.ndarray | Callable, n_gp: int = 4
    ) -> np.ndarray:
        """Consistent nodal forces of an edge traction [force / area].

        ``traction`` is a constant (tx, ty) or a callable ``t(x, n) -> (k, 2)``
        receiving points and outward unit normals, which covers exact-solution
        tractions ``sigma(x) @ n`` as well as pressures.
        """
        if len(edges) == 0:
            return np.zeros(self.n_dofs)
        edges, N, x, normal, wj = self._edge_quadrature(edges, n_gp)
        tfun = _as_field(traction)
        t = np.asarray(tfun(x.reshape(-1, 2), normal.reshape(-1, 2))).reshape(x.shape)
        fe = np.einsum("gk,egi,eg->eki", N, t, wj) * self.material.thickness
        dofs = np.stack([2 * edges, 2 * edges + 1], axis=-1)
        return assemble_vector(self.n_dofs, dofs, fe)

    def pressure_load(
        self, edges: np.ndarray, p: float | Callable[[np.ndarray], np.ndarray], n_gp: int = 4
    ) -> np.ndarray:
        """Normal pressure p (positive pushes into the body): t = -p n."""
        pf = p if callable(p) else (lambda x: np.full(x.shape[0], float(p)))
        return self.traction_load(edges, lambda x, n: -pf(x)[:, None] * n, n_gp)

    def stress_traction(self, stress: Callable[[np.ndarray], np.ndarray]) -> Callable:
        """Traction t = sigma n from a stress field returning (k, 3) Voigt stresses."""

        def t(x: np.ndarray, n: np.ndarray) -> np.ndarray:
            s = stress(x)
            return np.column_stack(
                [s[:, 0] * n[:, 0] + s[:, 2] * n[:, 1], s[:, 2] * n[:, 0] + s[:, 1] * n[:, 1]]
            )

        return t

    # --------------------------------------------------------------- solve --
    def solve(self, f: np.ndarray, bc: Dirichlet) -> Solution:
        u, r = solve_linear(self.stiffness(), f, bc)
        return Solution(self, u, r, f)


@dataclass
class Solution:
    model: Solid2D
    u_flat: np.ndarray
    reactions_flat: np.ndarray
    load: np.ndarray

    @property
    def displacement(self) -> np.ndarray:
        return self.u_flat.reshape(-1, 2)

    @property
    def reactions(self) -> np.ndarray:
        return self.reactions_flat.reshape(-1, 2)

    @property
    def strain_energy(self) -> float:
        return 0.5 * float(self.u_flat @ (self.model.stiffness() @ self.u_flat))

    def stress_at(self, rule: Rule) -> tuple[np.ndarray, np.ndarray]:
        """Points (m, g, 2) and stresses (m, g, 3) at the reference points of ``rule``."""
        g, eps = self.model.strain_at(rule, self.u_flat)
        return g.x, eps @ self.model.material.D.T

    def gauss_stress(self) -> tuple[np.ndarray, np.ndarray]:
        """Stresses at the stiffness integration points."""
        return self.stress_at(self.model.mesh.element.stiffness_rule)

    def nodal_stress(self) -> np.ndarray:
        """Gauss-point stresses extrapolated to element nodes, then averaged over cells."""
        mesh = self.model.mesh
        _, s_gp = self.gauss_stress()
        E = mesh.element.extrapolation_matrix()  # (nen, g)
        s_nodes = np.einsum("ag,mgk->mak", E, s_gp)
        acc = np.zeros((mesh.n_nodes, 3))
        cnt = np.zeros(mesh.n_nodes)
        np.add.at(acc, mesh.cells.ravel(), s_nodes.reshape(-1, 3))
        np.add.at(cnt, mesh.cells.ravel(), 1.0)
        return acc / cnt[:, None]

    def von_mises_nodal(self) -> np.ndarray:
        return self.model.material.von_mises(self.nodal_stress())

    # -------------------------------------------------------------- errors --
    def energy_error(
        self, exact_stress: Callable[[np.ndarray], np.ndarray], rule: Rule | None = None
    ) -> tuple[float, float]:
        """(||u - u_h||_E, ||u||_E) with ||v||_E^2 = int sigma(v) . C sigma(v) t dA.

        Computed from the exact stress field, so no exact displacement (and no
        rigid-body alignment) is needed.
        """
        rule = rule or default_error_rule(self.model.mesh.element)
        g, eps_h = self.model.strain_at(rule, self.u_flat)
        sig_h = eps_h @ self.model.material.D.T
        sig = np.asarray(exact_stress(g.x.reshape(-1, 2))).reshape(sig_h.shape)
        C = self.model.material.compliance
        dV = g.detJ * g.weights * self.model.material.thickness
        e = sig - sig_h
        err2 = np.einsum("mgk,kl,mgl,mg->", e, C, e, dV)
        ref2 = np.einsum("mgk,kl,mgl,mg->", sig, C, sig, dV)
        return float(np.sqrt(err2)), float(np.sqrt(ref2))

    def l2_error(
        self, exact_disp: Callable[[np.ndarray], np.ndarray], rule: Rule | None = None
    ) -> tuple[float, float]:
        """(||u - u_h||_L2, ||u||_L2)."""
        rule = rule or default_error_rule(self.model.mesh.element)
        g = geometry(self.model.mesh, rule)
        ue = self.displacement[self.model.mesh.cells]
        uh = np.einsum("ga,mai->mgi", g.N, ue)
        u = np.asarray(exact_disp(g.x.reshape(-1, 2))).reshape(uh.shape)
        dV = g.detJ * g.weights
        err2 = np.einsum("mgi,mgi,mg->", u - uh, u - uh, dV)
        ref2 = np.einsum("mgi,mgi,mg->", u, u, dV)
        return float(np.sqrt(err2)), float(np.sqrt(ref2))
