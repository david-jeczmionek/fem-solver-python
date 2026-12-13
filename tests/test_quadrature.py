import math

import numpy as np
import pytest

from femsolver.quadrature import gauss_line, gauss_square, gauss_triangle, gauss_triangle_collapsed


def _tri_monomial(i: int, j: int) -> float:
    # int_T xi^i eta^j dA over the unit right triangle = i! j! / (i + j + 2)!
    return math.factorial(i) * math.factorial(j) / math.factorial(i + j + 2)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_line_rule_exact_to_degree_2n_minus_1(n):
    x, w = gauss_line(n)
    for k in range(2 * n):
        exact = 0.0 if k % 2 else 2.0 / (k + 1)
        assert np.sum(w * x**k) == pytest.approx(exact, abs=1e-13)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_square_rule(n):
    p, w = gauss_square(n)
    assert w.sum() == pytest.approx(4.0)
    for i in range(2 * n):
        for j in range(2 * n):
            ex = (0.0 if i % 2 else 2 / (i + 1)) * (0.0 if j % 2 else 2 / (j + 1))
            assert np.sum(w * p[:, 0] ** i * p[:, 1] ** j) == pytest.approx(ex, abs=1e-13)


@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5, 6, 8])
def test_triangle_rule_exact(degree):
    p, w = gauss_triangle(degree)
    assert np.all(w > 0)
    for i in range(degree + 1):
        for j in range(degree + 1 - i):
            got = np.sum(w * p[:, 0] ** i * p[:, 1] ** j)
            assert got == pytest.approx(_tri_monomial(i, j), rel=1e-12, abs=1e-15)


def test_collapsed_rule_points_inside_triangle():
    p, w = gauss_triangle_collapsed(6)
    assert np.all(p >= 0) and np.all(p.sum(axis=1) <= 1)
    assert w.sum() == pytest.approx(0.5)
