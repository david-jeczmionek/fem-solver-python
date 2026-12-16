"""Isoparametric reference elements for 2D continuum analysis.

Node numbering (counter-clockwise, corners first, then mid-side nodes):

    T3: corners (0,0) (1,0) (0,1)
    T6: T3 corners + mid-sides of edges 0-1, 1-2, 2-0
    Q4: corners (-1,-1) (1,-1) (1,1) (-1,1)
    Q8: Q4 corners + mid-sides of edges 0-1, 1-2, 2-3, 3-0 (serendipity)
    Q9: Q8 nodes + centre (0,0) (biquadratic Lagrange)
    QM6: Q4 nodes plus two internal incompatible modes per displacement
         component (Wilson's Q6 with Taylor's correction), condensed out
         element by element in ``femsolver.solid2d``

Each local edge is stored as (start, end) or (start, end, mid) in
counter-clockwise order, so that the element interior lies to the left when
walking from ``start`` to ``end``. Boundary edges inherit this orientation,
which is what lets pressure loads use the outward normal without any
geometric test.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..quadrature import Rule, gauss_square, gauss_triangle

ShapeFn = Callable[[np.ndarray], np.ndarray]


def _t3_N(p: np.ndarray) -> np.ndarray:
    xi, eta = p[:, 0], p[:, 1]
    return np.column_stack([1.0 - xi - eta, xi, eta])


def _t3_dN(p: np.ndarray) -> np.ndarray:
    d = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    return np.broadcast_to(d, (p.shape[0], 3, 2)).copy()


def _t6_N(p: np.ndarray) -> np.ndarray:
    L2, L3 = p[:, 0], p[:, 1]
    L1 = 1.0 - L2 - L3
    return np.column_stack(
        [
            L1 * (2 * L1 - 1),
            L2 * (2 * L2 - 1),
            L3 * (2 * L3 - 1),
            4 * L1 * L2,
            4 * L2 * L3,
            4 * L3 * L1,
        ]
    )


def _t6_dN(p: np.ndarray) -> np.ndarray:
    L2, L3 = p[:, 0], p[:, 1]
    L1 = 1.0 - L2 - L3
    # dL1/dxi = dL1/deta = -1, dL2/dxi = 1, dL3/deta = 1
    dxi = np.column_stack(
        [
            -(4 * L1 - 1),
            4 * L2 - 1,
            np.zeros_like(L2),
            4 * (L1 - L2),
            4 * L3,
            -4 * L3,
        ]
    )
    deta = np.column_stack(
        [
            -(4 * L1 - 1),
            np.zeros_like(L2),
            4 * L3 - 1,
            -4 * L2,
            4 * L2,
            4 * (L1 - L3),
        ]
    )
    return np.stack([dxi, deta], axis=-1)


_Q4_CORNERS = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])


def _q4_N(p: np.ndarray) -> np.ndarray:
    xi, eta = p[:, :1], p[:, 1:]
    return 0.25 * (1 + xi * _Q4_CORNERS[:, 0]) * (1 + eta * _Q4_CORNERS[:, 1])


def _q4_dN(p: np.ndarray) -> np.ndarray:
    xi, eta = p[:, :1], p[:, 1:]
    a, b = _Q4_CORNERS[:, 0], _Q4_CORNERS[:, 1]
    dxi = 0.25 * a * (1 + eta * b)
    deta = 0.25 * b * (1 + xi * a)
    return np.stack([dxi, deta], axis=-1)


def _q8_N(p: np.ndarray) -> np.ndarray:
    xi, eta = p[:, 0], p[:, 1]
    out = np.empty((p.shape[0], 8))
    for i, (a, b) in enumerate(_Q4_CORNERS):
        out[:, i] = 0.25 * (1 + a * xi) * (1 + b * eta) * (a * xi + b * eta - 1)
    out[:, 4] = 0.5 * (1 - xi**2) * (1 - eta)
    out[:, 5] = 0.5 * (1 + xi) * (1 - eta**2)
    out[:, 6] = 0.5 * (1 - xi**2) * (1 + eta)
    out[:, 7] = 0.5 * (1 - xi) * (1 - eta**2)
    return out


def _q8_dN(p: np.ndarray) -> np.ndarray:
    xi, eta = p[:, 0], p[:, 1]
    dxi = np.empty((p.shape[0], 8))
    deta = np.empty((p.shape[0], 8))
    for i, (a, b) in enumerate(_Q4_CORNERS):
        dxi[:, i] = 0.25 * a * (1 + b * eta) * (2 * a * xi + b * eta)
        deta[:, i] = 0.25 * b * (1 + a * xi) * (a * xi + 2 * b * eta)
    dxi[:, 4] = -xi * (1 - eta)
    deta[:, 4] = -0.5 * (1 - xi**2)
    dxi[:, 5] = 0.5 * (1 - eta**2)
    deta[:, 5] = -(1 + xi) * eta
    dxi[:, 6] = -xi * (1 + eta)
    deta[:, 6] = 0.5 * (1 - xi**2)
    dxi[:, 7] = -0.5 * (1 - eta**2)
    deta[:, 7] = -(1 - xi) * eta
    return np.stack([dxi, deta], axis=-1)


def _lagrange2(x: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray]:
    """1D quadratic Lagrange function of the node at c in {-1, 0, 1}, and its derivative."""
    if c == 0:
        return 1 - x**2, -2 * x
    return 0.5 * x * (x + c), x + 0.5 * c


_Q9_NODES = np.vstack([_Q4_CORNERS, [[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, 0.0]]])


def _q9_N(p: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [_lagrange2(p[:, 0], a)[0] * _lagrange2(p[:, 1], b)[0] for a, b in _Q9_NODES]
    )


def _q9_dN(p: np.ndarray) -> np.ndarray:
    cols = []
    for a, b in _Q9_NODES:
        (lx, dlx), (ly, dly) = _lagrange2(p[:, 0], a), _lagrange2(p[:, 1], b)
        cols.append(np.column_stack([dlx * ly, lx * dly]))
    return np.stack(cols, axis=1)


def incompatible_dN(p: np.ndarray) -> np.ndarray:
    """Reference derivatives (g, 2 modes, 2) of the QM6 modes 1 - xi^2 and 1 - eta^2."""
    out = np.zeros((p.shape[0], 2, 2))
    out[:, 0, 0] = -2 * p[:, 0]
    out[:, 1, 1] = -2 * p[:, 1]
    return out


@dataclass(frozen=True)
class ElementType:
    """Reference element: shape functions, node layout, edges and default quadrature."""

    name: str
    family: str  # "tri" or "quad"
    order: int
    N: ShapeFn
    dN: ShapeFn
    nodes: np.ndarray
    edges: tuple[tuple[int, ...], ...]
    stiffness_rule: Rule = field(repr=False)
    reverse: tuple[int, ...] = field(repr=False)  # node permutation that flips orientation
    incompatible_modes: bool = False  # QM6: internal modes condensed out of the stiffness

    @property
    def n_nodes(self) -> int:
        return self.nodes.shape[0]

    @property
    def n_corners(self) -> int:
        return 3 if self.family == "tri" else 4

    def rule(self, degree: int) -> Rule:
        """Quadrature rule exact for polynomials of ``degree`` on the reference cell."""
        if self.family == "tri":
            return gauss_triangle(degree)
        return gauss_square(max(1, int(np.ceil((degree + 1) / 2.0))))

    def extrapolation_matrix(self) -> np.ndarray:
        """Matrix mapping stresses at the stiffness Gauss points to the element nodes.

        A polynomial is fitted through the Gauss-point values and evaluated at
        the nodes. For quads this is the tensor Lagrange interpolant through the
        n x n Gauss points; for triangles a complete polynomial of degree
        ``order - 1`` (constant for T3, linear for T6). Extrapolating from the
        Gauss points, rather than evaluating B at the nodes, uses the points
        where low-order elements are most accurate.
        """
        pts, _ = self.stiffness_rule
        if self.family == "quad":
            g = np.unique(np.round(pts[:, 0], 14))

            def lagrange(x: np.ndarray) -> np.ndarray:
                out = np.ones((x.shape[0], g.size))
                for j in range(g.size):
                    for k in range(g.size):
                        if k != j:
                            out[:, j] *= (x - g[k]) / (g[j] - g[k])
                return out

            # Basis value for Gauss point (i, j) = l_i(xi) * l_j(eta).
            def basis(p: np.ndarray) -> np.ndarray:
                lx, ly = lagrange(p[:, 0]), lagrange(p[:, 1])
                return np.einsum("ki,kj->kij", lx, ly).reshape(p.shape[0], -1)

        else:
            deg = self.order - 1

            def basis(p: np.ndarray) -> np.ndarray:
                cols = [np.ones(p.shape[0])]
                if deg >= 1:
                    cols += [p[:, 0], p[:, 1]]
                return np.column_stack(cols)

        A = basis(pts)  # (n_gp, n_basis)
        B = basis(self.nodes)  # (n_nodes, n_basis)
        return B @ np.linalg.pinv(A)


T3 = ElementType(
    name="T3",
    family="tri",
    order=1,
    N=_t3_N,
    dN=_t3_dN,
    nodes=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
    edges=((0, 1), (1, 2), (2, 0)),
    stiffness_rule=gauss_triangle(1),
    reverse=(0, 2, 1),
)

T6 = ElementType(
    name="T6",
    family="tri",
    order=2,
    N=_t6_N,
    dN=_t6_dN,
    nodes=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]),
    edges=((0, 1, 3), (1, 2, 4), (2, 0, 5)),
    stiffness_rule=gauss_triangle(2),
    reverse=(0, 2, 1, 5, 4, 3),
)

Q4 = ElementType(
    name="Q4",
    family="quad",
    order=1,
    N=_q4_N,
    dN=_q4_dN,
    nodes=_Q4_CORNERS.copy(),
    edges=((0, 1), (1, 2), (2, 3), (3, 0)),
    stiffness_rule=gauss_square(2),
    reverse=(0, 3, 2, 1),
)

Q8 = ElementType(
    name="Q8",
    family="quad",
    order=2,
    N=_q8_N,
    dN=_q8_dN,
    nodes=np.vstack([_Q4_CORNERS, [[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]]),
    edges=((0, 1, 4), (1, 2, 5), (2, 3, 6), (3, 0, 7)),
    stiffness_rule=gauss_square(3),
    reverse=(0, 3, 2, 1, 7, 6, 5, 4),
)

Q9 = ElementType(
    name="Q9",
    family="quad",
    order=2,
    N=_q9_N,
    dN=_q9_dN,
    nodes=_Q9_NODES.copy(),
    edges=((0, 1, 4), (1, 2, 5), (2, 3, 6), (3, 0, 7)),
    stiffness_rule=gauss_square(3),
    reverse=(0, 3, 2, 1, 7, 6, 5, 4, 8),
)

QM6 = ElementType(
    name="QM6",
    family="quad",
    order=1,
    N=_q4_N,
    dN=_q4_dN,
    nodes=_Q4_CORNERS.copy(),
    edges=((0, 1), (1, 2), (2, 3), (3, 0)),
    stiffness_rule=gauss_square(2),
    reverse=(0, 3, 2, 1),
    incompatible_modes=True,
)

ELEMENTS: dict[str, ElementType] = {e.name: e for e in (T3, T6, Q4, Q8, Q9, QM6)}


def get_element(name: str | ElementType) -> ElementType:
    if isinstance(name, ElementType):
        return name
    try:
        return ELEMENTS[name.upper()]
    except KeyError as exc:
        raise ValueError(f"unknown element '{name}', choose from {sorted(ELEMENTS)}") from exc


def edge_shape(n_edge_nodes: int, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1D shape functions and derivatives on an edge, s in [-1, 1].

    Node order matches the edge tuples: (start, end) or (start, end, mid).
    """
    s = np.asarray(s, dtype=float)
    if n_edge_nodes == 2:
        N = np.column_stack([0.5 * (1 - s), 0.5 * (1 + s)])
        dN = np.column_stack([-0.5 * np.ones_like(s), 0.5 * np.ones_like(s)])
    elif n_edge_nodes == 3:
        N = np.column_stack([0.5 * s * (s - 1), 0.5 * s * (s + 1), 1 - s**2])
        dN = np.column_stack([s - 0.5, s + 0.5, -2 * s])
    else:
        raise ValueError("edges have 2 or 3 nodes")
    return N, dN
