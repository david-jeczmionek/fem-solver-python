"""Gauss quadrature rules on the reference line, square and triangle.

Reference domains:
    line      s in [-1, 1]
    square    (xi, eta) in [-1, 1]^2
    triangle  xi >= 0, eta >= 0, xi + eta <= 1  (area 1/2)

Triangle rules of arbitrary order are built by collapsing a tensor Gauss rule
onto the triangle (Duffy transform). The fixed low-order rules are kept because
they are the textbook choices for element stiffness integration and give the
exact integration count that the element formulations are usually quoted with.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

Rule = tuple[np.ndarray, np.ndarray]


@lru_cache(maxsize=None)
def _leggauss(n: int) -> Rule:
    if n < 1:
        raise ValueError("number of Gauss points must be >= 1")
    x, w = np.polynomial.legendre.leggauss(n)
    x.setflags(write=False)
    w.setflags(write=False)
    return x, w


def gauss_line(n: int) -> Rule:
    """n-point Gauss-Legendre rule on [-1, 1]; exact for degree 2n - 1."""
    return _leggauss(n)


def gauss_square(n: int) -> Rule:
    """n x n tensor Gauss rule on [-1, 1]^2; exact for degree 2n - 1 in each variable."""
    x, w = _leggauss(n)
    xi, eta = np.meshgrid(x, x, indexing="xy")
    wx, wy = np.meshgrid(w, w, indexing="xy")
    pts = np.column_stack([xi.ravel(), eta.ravel()])
    return pts, (wx * wy).ravel()


def gauss_triangle_collapsed(n: int) -> Rule:
    """Collapsed (Duffy) n x n rule on the reference triangle.

    Exact for total degree 2n - 2 at least; all weights are positive, which makes
    it a safe choice for error integrals where high-order fixed rules with
    negative weights are not wanted.
    """
    x, w = _leggauss(n)
    u, v = np.meshgrid(x, x, indexing="ij")
    wu, wv = np.meshgrid(w, w, indexing="ij")
    eta = 0.5 * (1.0 + v)
    xi = 0.5 * (1.0 + u) * (1.0 - eta)
    weights = wu * wv * (1.0 - eta) / 4.0
    return np.column_stack([xi.ravel(), eta.ravel()]), weights.ravel()


def gauss_triangle(degree: int) -> Rule:
    """Positive-weight triangle rule exact for polynomials of the given total degree."""
    if degree <= 1:
        return np.array([[1.0 / 3.0, 1.0 / 3.0]]), np.array([0.5])
    if degree == 2:
        pts = np.array([[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]])
        return pts, np.full(3, 1.0 / 6.0)
    if degree <= 5:
        # 7-point degree-5 rule (Radon / Dunavant).
        a1, b1, w1 = 0.059715871789770, 0.470142064105115, 0.132394152788506
        a2, b2, w2 = 0.797426985353087, 0.101286507323456, 0.125939180544827
        bary = np.array(
            [
                [1 / 3, 1 / 3, 1 / 3],
                [a1, b1, b1],
                [b1, a1, b1],
                [b1, b1, a1],
                [a2, b2, b2],
                [b2, a2, b2],
                [b2, b2, a2],
            ]
        )
        w = np.array([0.225, w1, w1, w1, w2, w2, w2]) * 0.5
        return bary[:, 1:].copy(), w
    n = int(np.ceil((degree + 2) / 2.0))
    return gauss_triangle_collapsed(n)
