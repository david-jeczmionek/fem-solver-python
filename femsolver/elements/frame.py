"""2D Euler-Bernoulli frames: axial bar + bending beam with three dofs per node (u, v, theta).

The transverse shape functions are the cubic Hermite polynomials. They are the
exact homogeneous solutions of EI v'''' = 0, so with consistent load vectors
(``int N^T q dx``, evaluated exactly here) the nodal displacements and the
member end forces are exact for the linearly varying distributed loads and
concentrated member loads supported here, whatever the number of elements.
The validation tests rely on that property and use tight tolerances.

Sign conventions
----------------
Global axes x right, y up, rotations and moments counter-clockwise positive.
Member local axis x' runs from node i to node j, y' is x' rotated by +90 deg.
``end_forces`` are the forces/moments the nodes exert on the member, in local
axes: (N_i, V_i, M_i, N_j, V_j, M_j). Internal force diagrams use tension
positive for N, sagging positive for M (bottom fibre, -y' side, in tension) and
V = dM/dx.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ..quadrature import gauss_line
from ..solver import Dirichlet, assemble_matrix, solve_linear

Axes = Literal["local", "global"]


@dataclass(frozen=True)
class DistributedLoad:
    """Linearly varying load per unit length on one member.

    ``w_start``/``w_end`` are (component 1, component 2) at node i / node j:
    (axial, transverse) for ``axes='local'``, (wx, wy) for ``axes='global'``.
    A global load is per unit member length (self weight), not per projected length.
    """

    member: int
    w_start: Sequence[float]
    w_end: Sequence[float] | None = None
    axes: Axes = "local"


@dataclass(frozen=True)
class PointLoad:
    """Concentrated force and/or couple applied inside a member at distance ``a`` from node i."""

    member: int
    a: float
    force: Sequence[float] = (0.0, 0.0)
    moment: float = 0.0
    axes: Axes = "local"


def hermite(xi: np.ndarray, L: float) -> tuple[np.ndarray, np.ndarray]:
    """Cubic Hermite functions (v1, theta1, v2, theta2) and their x-derivatives."""
    xi = np.asarray(xi, dtype=float)
    H = np.column_stack(
        [
            1 - 3 * xi**2 + 2 * xi**3,
            L * (xi - 2 * xi**2 + xi**3),
            3 * xi**2 - 2 * xi**3,
            L * (xi**3 - xi**2),
        ]
    )
    dH = np.column_stack(
        [
            (6 * xi**2 - 6 * xi) / L,
            1 - 4 * xi + 3 * xi**2,
            (6 * xi - 6 * xi**2) / L,
            3 * xi**2 - 2 * xi,
        ]
    )
    return H, dH


def local_stiffness(E: float, A: float, I: float, L: float) -> np.ndarray:
    a = E * A / L
    b = 12 * E * I / L**3
    c = 6 * E * I / L**2
    d = 4 * E * I / L
    e = 2 * E * I / L
    return np.array(
        [
            [a, 0, 0, -a, 0, 0],
            [0, b, c, 0, -b, c],
            [0, c, d, 0, -c, e],
            [-a, 0, 0, a, 0, 0],
            [0, -b, -c, 0, b, -c],
            [0, c, e, 0, -c, d],
        ]
    )


def rotation(c: float, s: float) -> np.ndarray:
    R = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    T = np.zeros((6, 6))
    T[:3, :3] = R
    T[3:, 3:] = R
    return T


@dataclass
class FrameResult:
    displacement: np.ndarray  # (n, 3): u, v, theta
    reactions: np.ndarray  # (n, 3): Rx, Ry, Mz
    end_forces: np.ndarray  # (m, 6) local, on the member
    frame: Frame2D = field(repr=False)
    member_loads: tuple = field(repr=False, default=())

    def internal_forces(self, member: int, n: int = 101) -> dict[str, np.ndarray]:
        return self.frame.internal_forces(self, member, n)

    def deflected_shape(self, member: int, n: int = 21, scale: float = 1.0) -> np.ndarray:
        return self.frame.deflected_shape(self, member, n, scale)


class Frame2D:
    """Plane frame of ``members`` joining ``nodes``; E, A, I scalars or per member."""

    def __init__(self, nodes, members, E, A, I):
        self.nodes = np.asarray(nodes, dtype=float)
        self.members = np.asarray(members, dtype=np.int64)
        if self.nodes.ndim != 2 or self.nodes.shape[1] != 2:
            raise ValueError("frame nodes must have shape (n, 2)")
        if self.members.ndim != 2 or self.members.shape[1] != 2:
            raise ValueError("members must have shape (m, 2)")
        if self.members.min() < 0 or self.members.max() >= len(self.nodes):
            raise ValueError("member refers to a node that does not exist")
        m = self.members.shape[0]
        self.E = np.broadcast_to(np.asarray(E, dtype=float), (m,)).copy()
        self.A = np.broadcast_to(np.asarray(A, dtype=float), (m,)).copy()
        self.I = np.broadcast_to(np.asarray(I, dtype=float), (m,)).copy()
        d = self.nodes[self.members[:, 1]] - self.nodes[self.members[:, 0]]
        self.length = np.linalg.norm(d, axis=1)
        if np.any(self.length <= 0):
            raise ValueError("zero-length member")
        self.cos = d[:, 0] / self.length
        self.sin = d[:, 1] / self.length

    @property
    def n_dofs(self) -> int:
        return 3 * self.nodes.shape[0]

    def member_dofs(self) -> np.ndarray:
        i, j = self.members[:, 0], self.members[:, 1]
        return np.hstack([3 * i[:, None] + np.arange(3), 3 * j[:, None] + np.arange(3)])

    def T(self, e: int) -> np.ndarray:
        return rotation(self.cos[e], self.sin[e])

    def k_local(self, e: int) -> np.ndarray:
        return local_stiffness(self.E[e], self.A[e], self.I[e], self.length[e])

    def stiffness(self):
        ke = np.stack([self.T(e).T @ self.k_local(e) @ self.T(e) for e in range(len(self.members))])
        return assemble_matrix(self.n_dofs, self.member_dofs(), ke)

    def _to_local(self, e: int, vec: Sequence[float], axes: Axes) -> np.ndarray:
        v = np.asarray(vec, dtype=float)
        if axes == "local":
            return v
        c, s = self.cos[e], self.sin[e]
        return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])

    def equivalent_load(self, load: DistributedLoad | PointLoad) -> np.ndarray:
        """Consistent (fixed-end) nodal load vector in local axes."""
        e = load.member
        L = self.length[e]
        f = np.zeros(6)
        if isinstance(load, DistributedLoad):
            w0 = self._to_local(e, load.w_start, load.axes)
            w1 = w0 if load.w_end is None else self._to_local(e, load.w_end, load.axes)
            s, w = gauss_line(4)
            xi = 0.5 * (s + 1)
            wt = 0.5 * w * L
            q = w0[None, :] + (w1 - w0)[None, :] * xi[:, None]
            H, _ = hermite(xi, L)
            f[0] = np.sum(wt * (1 - xi) * q[:, 0])
            f[3] = np.sum(wt * xi * q[:, 0])
            f[[1, 2, 4, 5]] = np.einsum("g,gk,g->k", wt, H, q[:, 1])
        elif isinstance(load, PointLoad):
            if not 0.0 <= load.a <= L:
                raise ValueError("point load position outside the member")
            P = self._to_local(e, load.force, load.axes)
            xi = np.array([load.a / L])
            H, dH = hermite(xi, L)
            f[0] = (1 - xi[0]) * P[0]
            f[3] = xi[0] * P[0]
            f[[1, 2, 4, 5]] = H[0] * P[1] + dH[0] * load.moment
        else:
            raise TypeError("unknown member load")
        return f

    def solve(
        self,
        nodal_loads: Mapping[int, Sequence[float]],
        supports: Mapping[int, Sequence[bool]],
        member_loads: Sequence[DistributedLoad | PointLoad] = (),
        settlements: Mapping[int, Sequence[float]] | None = None,
    ) -> FrameResult:
        """Linear static solve.

        ``nodal_loads``: {node: (Fx, Fy, Mz)}; ``supports``: {node: (fix_u, fix_v, fix_theta)};
        ``settlements``: optional prescribed values {node: (u, v, theta)} at fixed dofs.
        """
        for ld in member_loads:
            if not 0 <= ld.member < len(self.members):
                raise IndexError(f"member load refers to member {ld.member}, which does not exist")
        F = np.zeros(self.n_dofs)
        for node, vec in nodal_loads.items():
            F[3 * node : 3 * node + 3] += np.asarray(vec, dtype=float)
        f_eq_local = np.zeros((len(self.members), 6))
        for ld in member_loads:
            f_eq_local[ld.member] += self.equivalent_load(ld)
        dofs = self.member_dofs()
        for e in range(len(self.members)):
            np.add.at(F, dofs[e], self.T(e).T @ f_eq_local[e])
        bc = Dirichlet()
        settlements = settlements or {}
        for node, flags in supports.items():
            if len(flags) != 3:
                raise ValueError(f"support at node {node} needs 3 flags (u, v, theta)")
            vals = settlements.get(node, (0.0, 0.0, 0.0))
            for k, fixed in enumerate(flags):
                if fixed:
                    bc.add(3 * node + k, vals[k])
        for node, vals in settlements.items():
            flags = tuple(supports.get(node, (False,) * 3))
            if any(v != 0.0 and not fixed for v, fixed in zip(vals, flags)):
                raise ValueError(f"settlement at node {node} on a dof that is not fixed")
        u, r = solve_linear(self.stiffness(), F, bc)
        end = np.stack(
            [
                self.k_local(e) @ self.T(e) @ u[dofs[e]] - f_eq_local[e]
                for e in range(len(self.members))
            ]
        )
        return FrameResult(u.reshape(-1, 3), r.reshape(-1, 3), end, self, tuple(member_loads))

    # -------------------------------------------------------- post-process --
    def internal_forces(self, res: FrameResult, e: int, n: int = 101) -> dict[str, np.ndarray]:
        """Axial force N (tension +), shear V = dM/dx and sagging moment M along member e."""
        if not 0 <= e < len(self.members):
            raise IndexError(f"member {e} does not exist")
        L = self.length[e]
        x = np.linspace(0.0, L, n)
        N1, V1, M1 = res.end_forces[e, :3]
        N = np.full(n, -N1)
        V = np.full(n, V1)
        M = -M1 + V1 * x
        s, w = gauss_line(4)
        for ld in res.member_loads:
            if ld.member != e:
                continue
            if isinstance(ld, DistributedLoad):
                w0 = self._to_local(e, ld.w_start, ld.axes)
                w1 = w0 if ld.w_end is None else self._to_local(e, ld.w_end, ld.axes)
                # integrals over [0, x] of q and q*(x - t), exact for linear q
                t = 0.5 * (s[None, :] + 1) * x[:, None]
                wt = 0.5 * w[None, :] * x[:, None]
                q = w0[None, None, :] + (w1 - w0)[None, None, :] * (t / L)[..., None]
                N -= np.sum(wt * q[..., 0], axis=1)
                V += np.sum(wt * q[..., 1], axis=1)
                M += np.sum(wt * q[..., 1] * (x[:, None] - t), axis=1)
            else:
                P = self._to_local(e, ld.force, ld.axes)
                past = x > ld.a
                N[past] -= P[0]
                V[past] += P[1]
                M[past] += P[1] * (x[past] - ld.a) - ld.moment
        return {"x": x, "N": N, "V": V, "M": M}

    def deflected_shape(
        self, res: FrameResult, e: int, n: int = 21, scale: float = 1.0
    ) -> np.ndarray:
        """Global coordinates of the displaced member axis (Hermite interpolation of nodal dofs).

        Exact at the nodes only: the particular solution of a member load is not
        added, so with few elements per loaded member the curve between nodes is
        approximate. ``internal_forces`` does include member loads.
        """
        L = self.length[e]
        ue = res.displacement[self.members[e]].ravel()
        ul = self.T(e) @ ue
        xi = np.linspace(0.0, 1.0, n)
        H, _ = hermite(xi, L)
        u_ax = (1 - xi) * ul[0] + xi * ul[3]
        v_tr = H @ ul[[1, 2, 4, 5]]
        c, s = self.cos[e], self.sin[e]
        x0 = self.nodes[self.members[e, 0]]
        base = x0[None, :] + np.outer(xi * L, [c, s])
        disp = np.column_stack([c * u_ax - s * v_tr, s * u_ax + c * v_tr])
        return base + scale * disp
