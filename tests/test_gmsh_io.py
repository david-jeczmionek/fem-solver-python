"""Gmsh reader, on meshes written by Gmsh 4.14 (examples/make_gmsh_meshes.py)."""

from pathlib import Path

import numpy as np
import pytest

import femsolver as fs
from femsolver import problems
from femsolver.analytical import Kirsch
from femsolver.gmsh_io import read_msh
from femsolver.solid2d import geometry

DATA = Path(__file__).parent / "meshes"
A, B = 1.0, 5.0
KINDS = {"t3": "T3", "t6": "T6", "q4": "Q4", "q8": "Q8", "q9": "Q9"}


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_cells_groups_and_area(kind):
    d = read_msh(DATA / f"plate_hole_{kind}.msh")
    m = d.mesh
    assert m.element.name == KINDS[kind]
    assert np.all(geometry(m, m.element.stiffness_rule).detJ > 0)
    assert np.unique(m.cells).size == m.n_nodes
    assert set(d.edges) == {"hole", "bottom", "right", "top", "left"}
    np.testing.assert_array_equal(d.cells["plate"], np.arange(m.n_cells))
    # every boundary edge is in exactly one group
    assert sum(len(e) for e in d.edges.values()) == len(m.boundary_edges())
    exact = B * B - 0.25 * np.pi * A * A
    # chords cut the arc for linear cells; quadratic ones have mid-side nodes on it
    assert m.area() == pytest.approx(exact, rel=2e-3 if m.element.order == 1 else 1e-6)
    r = np.hypot(*m.nodes[np.unique(d.edges["hole"])].T)
    assert np.allclose(r, A, rtol=1e-12)
    for name, axis, value in (("left", 0, 0.0), ("bottom", 1, 0.0), ("right", 0, B), ("top", 1, B)):
        assert np.allclose(m.nodes[d.nodes[name], axis], value, atol=1e-12)


@pytest.mark.parametrize("kind", ["t6", "q8"])
def test_group_edges_have_the_domain_on_their_left(kind):
    """Outward normals: into the hole on the arc, +x on the right edge."""
    d = read_msh(DATA / f"plate_hole_{kind}.msh")
    model = fs.Solid2D(d.mesh, fs.plane_stress(1.0, 0.3))
    f = model.traction_load(d.edges["hole"], lambda x, n: n).reshape(-1, 2)
    # int n ds over the quarter arc, with n pointing to the centre: (-1, -1) * a
    assert f.sum(axis=0) == pytest.approx([-A, -A], rel=1e-6)
    f = model.traction_load(d.edges["right"], lambda x, n: n).reshape(-1, 2)
    assert f.sum(axis=0) == pytest.approx([B, 0.0], abs=1e-12)


def test_format_2_2_reads_as_the_same_mesh():
    v4, v2 = (read_msh(DATA / f) for f in ("plate_hole_t6.msh", "plate_hole_t6_v22.msh"))
    np.testing.assert_allclose(v2.mesh.nodes, v4.mesh.nodes, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(v2.mesh.cells, v4.mesh.cells)
    for name in v4.edges:
        np.testing.assert_array_equal(np.sort(v2.edges[name], 0), np.sort(v4.edges[name], 0))


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_kirsch_on_unstructured_gmsh_meshes(kind):
    """Kirsch tractions on the outer edges: the energy error is that of a converging mesh."""
    d = read_msh(DATA / f"plate_hole_{kind}.msh")
    mat = fs.plane_stress(problems.E_REF, problems.NU_REF)
    ex = Kirsch(1.0, A, mat)
    model = fs.Solid2D(d.mesh, mat)
    outer = np.vstack([d.edges["right"], d.edges["top"]])
    f = model.traction_load(outer, model.stress_traction(ex.stress))
    bc = (
        fs.Dirichlet().add(model.dofs(d.nodes["left"], "x")).add(model.dofs(d.nodes["bottom"], "y"))
    )
    sol = model.solve(f, bc)
    err, ref = sol.energy_error(ex.stress)
    assert err / ref < (0.15 if d.mesh.element.order == 1 else 0.03)


SMALL_V22 = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
5
1 0 0 0
2 1 0 0
3 1 1 0
4 0 1 0
5 2 0 {z}
$EndNodes
$Elements
{n}
1 3 2 1 1 1 2 3 4
{extra}$EndElements
"""


def test_small_hand_written_file_and_rejections(tmp_path):
    def read(z="0", extra=""):
        path = tmp_path / "small.msh"
        n = 1 + extra.count("\n")
        path.write_text(SMALL_V22.format(z=z, n=n, extra=extra))
        return read_msh(path)

    d = read()
    assert d.mesh.element.name == "Q4" and d.mesh.n_nodes == 4  # node 5 is unused
    assert d.mesh.area() == pytest.approx(1.0)
    assert d.nodes["1"].tolist() == [0, 1, 2, 3]  # unnamed group: by number
    with pytest.raises(ValueError, match="one surface element type"):
        read(extra="2 2 2 1 1 2 5 3\n")
    with pytest.raises(ValueError, match="plane z = 0"):
        read(z="1", extra="2 3 2 1 1 2 5 5 3\n")
    with pytest.raises(ValueError, match="only 2D"):
        read(extra="2 4 2 1 1 1 2 3 5\n")
    with pytest.raises(ValueError, match="unknown Gmsh element type"):
        read(extra="2 99 2 1 1 1 2\n")
    text = (DATA / "plate_hole_t3.msh").read_text()
    binary = tmp_path / "binary.msh"
    binary.write_text(text.replace("4.1 0 8", "4.1 1 8", 1))
    with pytest.raises(ValueError, match="binary"):
        read_msh(binary)
