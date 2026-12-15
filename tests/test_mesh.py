import numpy as np
import pytest

from femsolver import mesh as fm
from femsolver.solid2d import geometry

ELEMS = ["T3", "Q4", "T6", "Q8"]


@pytest.mark.parametrize("el", ELEMS)
def test_rectangle_counts_and_area(el):
    m = fm.rectangle(3.0, 2.0, 6, 4, el)
    n_cells = 24 * (2 if el.startswith("T") else 1)
    assert m.n_cells == n_cells
    expected_nodes = {"T3": 35, "Q4": 35, "T6": 13 * 9, "Q8": 13 * 9 - 24}[el]
    assert m.n_nodes == expected_nodes
    assert m.area() == pytest.approx(6.0, rel=1e-12)
    assert np.unique(m.cells).size == m.n_nodes  # no orphan nodes


@pytest.mark.parametrize("el", ELEMS)
def test_boundary_edges_cover_perimeter(el):
    m = fm.rectangle(3.0, 2.0, 6, 4, el)
    e = m.boundary_edges()
    assert len(e) == 2 * (6 + 4)
    length = np.linalg.norm(m.nodes[e[:, 1]] - m.nodes[e[:, 0]], axis=1).sum()
    assert length == pytest.approx(10.0)
    # domain on the left: outward normal of the bottom edge points to -y
    bottom = m.edges_where(lambda x: np.isclose(x[:, 1], 0.0))
    t = m.nodes[bottom[:, 1]] - m.nodes[bottom[:, 0]]
    assert np.all(t[:, 0] > 0)


@pytest.mark.parametrize("el", ELEMS)
def test_plate_with_hole_geometry(el):
    a, W = 1.0, 4.0
    m = fm.plate_with_hole(a, W, n_arc=6, n_radial=8, element=el)
    g = geometry(m, m.element.stiffness_rule)
    assert np.all(g.detJ > 0)
    exact = W * W - 0.25 * np.pi * a * a
    tol = 5e-3 if m.element.order == 1 else 1e-5  # straight chords vs isoparametric arcs
    assert m.area() == pytest.approx(exact, rel=tol)
    hole = m.edges_where(lambda x: np.hypot(x[:, 0], x[:, 1]) < a + 1e-9)
    assert len(hole) == 12
    r = np.hypot(*m.nodes[np.unique(hole)].T)
    assert np.allclose(r, a)  # every hole node, mid-side ones included, sits on the arc


def test_merge_fuses_shared_ray():
    m = fm.plate_with_hole(1.0, 3.0, n_arc=4, n_radial=5, element="Q4")
    # two 4x5 blocks of (5 x 6) nodes, sharing one line of 6 nodes
    assert m.n_nodes == 2 * 5 * 6 - 6


@pytest.mark.parametrize("el", ["T3", "Q4"])
def test_to_quadratic(el):
    m = fm.patch_mesh(el)
    q = fm.to_quadratic(m)
    assert q.element.order == 2
    assert q.area() == pytest.approx(m.area())
    assert q.area() == pytest.approx(0.24 * 0.12)


def test_geometric_breaks():
    b = fm.geometric_breaks(5, 16.0)
    d = np.diff(b)
    assert b[0] == 0 and b[-1] == pytest.approx(1)
    assert d[-1] / d[0] == pytest.approx(16.0)


def test_orientation_is_fixed_for_clockwise_mapping():
    # mirror mapping x -> -x flips orientation; the generator must repair it
    m = fm.mapped_mesh(
        lambda p: np.column_stack([-p[:, 0], p[:, 1]]),
        np.linspace(0, 1, 3),
        np.linspace(0, 1, 3),
        "Q8",
    )
    g = geometry(m, m.element.stiffness_rule)
    assert np.all(g.detJ > 0)


def test_degenerate_cell_is_rejected():
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])  # collinear: zero area
    m = fm.Mesh(nodes, np.array([[0, 1, 2]]), "T3")
    with pytest.raises(ValueError):
        geometry(m, m.element.stiffness_rule)
