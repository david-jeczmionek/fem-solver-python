import numpy as np
import pytest

from femsolver.elements import ELEMENTS, edge_shape

RNG = np.random.default_rng(0)


def _random_points(et, k=20):
    if et.family == "quad":
        return RNG.uniform(-1, 1, size=(k, 2))
    p = RNG.uniform(0, 1, size=(k, 2))
    flip = p.sum(axis=1) > 1
    p[flip] = 1 - p[flip]
    return p


@pytest.mark.parametrize("name", sorted(ELEMENTS))
def test_kronecker_delta_at_nodes(name):
    et = ELEMENTS[name]
    assert np.allclose(et.N(et.nodes), np.eye(et.n_nodes), atol=1e-14)


@pytest.mark.parametrize("name", sorted(ELEMENTS))
def test_partition_of_unity_and_linear_completeness(name):
    et = ELEMENTS[name]
    p = _random_points(et)
    N = et.N(p)
    assert np.allclose(N.sum(axis=1), 1.0)
    # sum_a N_a x_a reproduces x: needed for the patch test
    assert np.allclose(N @ et.nodes, p)
    dN = et.dN(p)
    assert np.allclose(dN.sum(axis=1), 0.0, atol=1e-13)


@pytest.mark.parametrize("name", sorted(ELEMENTS))
def test_derivatives_match_finite_differences(name):
    et = ELEMENTS[name]
    p = _random_points(et, 8) * 0.9
    h = 1e-6
    for k in range(2):
        dp = np.zeros(2)
        dp[k] = h
        fd = (et.N(p + dp) - et.N(p - dp)) / (2 * h)
        assert np.allclose(et.dN(p)[:, :, k], fd, atol=1e-8)


@pytest.mark.parametrize("name", sorted(ELEMENTS))
def test_extrapolation_reproduces_complete_polynomials(name):
    """Gauss-point values of a polynomial of degree order-1 extrapolate to exact nodal values."""
    et = ELEMENTS[name]
    pts, _ = et.stiffness_rule
    E = et.extrapolation_matrix()
    f = (lambda p: 2 + 0 * p[:, 0]) if et.order == 1 else (lambda p: 2 + 3 * p[:, 0] - p[:, 1])
    assert np.allclose(E @ f(pts), f(et.nodes))
    if name == "Q4":  # bilinear through 2x2 points
        g = lambda p: 1 + p[:, 0] - 2 * p[:, 1] + 0.5 * p[:, 0] * p[:, 1]  # noqa: E731
        assert np.allclose(E @ g(pts), g(et.nodes))


@pytest.mark.parametrize("name", sorted(ELEMENTS))
def test_edges_are_counter_clockwise(name):
    et = ELEMENTS[name]
    centre = et.nodes.mean(axis=0)
    for edge in et.edges:
        a, b = et.nodes[edge[0]], et.nodes[edge[1]]
        t = b - a
        to_centre = centre - a
        assert t[0] * to_centre[1] - t[1] * to_centre[0] > 0  # interior on the left
        if len(edge) == 3:
            assert np.allclose(et.nodes[edge[2]], 0.5 * (a + b))


@pytest.mark.parametrize("k", [2, 3])
def test_edge_shape_functions(k):
    s = np.linspace(-1, 1, 7)
    N, dN = edge_shape(k, s)
    assert np.allclose(N.sum(axis=1), 1)
    assert np.allclose(dN.sum(axis=1), 0)
