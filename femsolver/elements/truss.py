"""Pin-jointed bar (truss) structures in 2D and 3D.

A bar carries axial force only. Its global stiffness is
``EA/L * [[c c^T, -c c^T], [-c c^T, c c^T]]`` with ``c`` the unit vector from
node i to node j, which is the same expression in 2D and 3D; the code is
therefore written once for any spatial dimension.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from ..solver import Dirichlet, assemble_matrix, solve_linear


@dataclass
class TrussResult:
    displacement: np.ndarray  # (n, dim)
    reactions: np.ndarray  # (n, dim)
    axial_force: np.ndarray  # (m,), tension positive
    stress: np.ndarray  # (m,)
    elongation: np.ndarray  # (m,)


class Truss:
    """Truss of ``members`` (pairs of node indices) joining ``nodes`` (n, 2 or 3)."""

    def __init__(
        self,
        nodes: np.ndarray,
        members: np.ndarray,
        E: float | np.ndarray,
        A: float | np.ndarray,
    ):
        self.nodes = np.asarray(nodes, dtype=float)
        self.members = np.asarray(members, dtype=np.int64)
        if self.nodes.ndim != 2 or self.nodes.shape[1] not in (2, 3):
            raise ValueError("nodes must be (n, 2) or (n, 3)")
        if self.members.ndim != 2 or self.members.shape[1] != 2:
            raise ValueError("members must be (m, 2)")
        m = self.members.shape[0]
        self.E = np.broadcast_to(np.asarray(E, dtype=float), (m,)).copy()
        self.A = np.broadcast_to(np.asarray(A, dtype=float), (m,)).copy()
        d = self.nodes[self.members[:, 1]] - self.nodes[self.members[:, 0]]
        self.length = np.linalg.norm(d, axis=1)
        if np.any(self.length <= 0):
            raise ValueError("zero-length member")
        self.direction = d / self.length[:, None]

    @property
    def dim(self) -> int:
        return self.nodes.shape[1]

    @property
    def n_dofs(self) -> int:
        return self.nodes.size

    def member_dofs(self) -> np.ndarray:
        d = self.dim
        i, j = self.members[:, 0], self.members[:, 1]
        return np.hstack([d * i[:, None] + np.arange(d), d * j[:, None] + np.arange(d)])

    def element_stiffness(self) -> np.ndarray:
        c = self.direction
        cc = np.einsum("mi,mj->mij", c, c) * (self.E * self.A / self.length)[:, None, None]
        return np.block([[cc, -cc], [-cc, cc]])

    def stiffness(self):
        return assemble_matrix(self.n_dofs, self.member_dofs(), self.element_stiffness())

    def solve(
        self,
        loads: Mapping[int, Sequence[float]] | np.ndarray,
        supports: Mapping[int, Sequence[bool]],
    ) -> TrussResult:
        """``loads``: {node: force vector} or (n, dim) array; ``supports``: {node: fixed flags}."""
        d = self.dim
        F = np.zeros((self.nodes.shape[0], d))
        if isinstance(loads, Mapping):
            for node, vec in loads.items():
                F[node] += np.asarray(vec, dtype=float)
        else:
            loads = np.asarray(loads, dtype=float)
            if loads.shape != F.shape:
                raise ValueError(f"loads must have shape {F.shape}, got {loads.shape}")
            F[:] = loads
        bc = Dirichlet()
        for node, flags in supports.items():
            flags = tuple(flags)
            if len(flags) != d:
                raise ValueError(f"support at node {node} needs {d} flags")
            for k, fixed in enumerate(flags):
                if fixed:
                    bc.add(d * node + k, 0.0)
        u, r = solve_linear(self.stiffness(), F.ravel(), bc)
        U = u.reshape(-1, d)
        elong = np.einsum(
            "mi,mi->m", self.direction, U[self.members[:, 1]] - U[self.members[:, 0]]
        )
        N = self.E * self.A / self.length * elong
        return TrussResult(U, r.reshape(-1, d), N, N / self.A, elong)
