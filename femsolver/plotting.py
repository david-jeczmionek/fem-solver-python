"""Matplotlib helpers for meshes, contours and deformed shapes (matplotlib is optional)."""

from __future__ import annotations

import numpy as np

from .mesh import Mesh

BLUE = "#257de0"
ORANGE = "#f47230"
GREY = "#8c8c8c"
BLACK = "#000000"

# Sub-triangles used to draw a field over each element type with linear interpolation.
_SUBTRI = {
    "T3": [(0, 1, 2)],
    "Q4": [(0, 1, 2), (0, 2, 3)],
    "T6": [(0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)],
    "QM6": [(0, 1, 2), (0, 2, 3)],
    "Q8": [(0, 4, 7), (4, 1, 5), (5, 2, 6), (6, 3, 7), (4, 5, 7), (5, 6, 7)],
    "Q9": [(0, 4, 8), (0, 8, 7), (4, 1, 5), (4, 5, 8), (8, 5, 2), (8, 2, 6), (7, 8, 6), (7, 6, 3)],
}


def triangulation(mesh: Mesh, nodes: np.ndarray | None = None):
    import matplotlib.tri as mtri

    X = mesh.nodes if nodes is None else nodes
    sub = np.array(_SUBTRI[mesh.element.name])
    tris = mesh.cells[:, sub].reshape(-1, 3)
    return mtri.Triangulation(X[:, 0], X[:, 1], tris)


def element_outlines(mesh: Mesh, nodes: np.ndarray | None = None) -> list[np.ndarray]:
    """Closed polylines of each element boundary (through mid-side nodes for T6/Q8/Q9)."""
    X = mesh.nodes if nodes is None else nodes
    order = []
    for edge in mesh.element.edges:
        order += [edge[0]] + ([edge[2]] if len(edge) == 3 else [])
    order.append(mesh.element.edges[0][0])
    return [X[c[order]] for c in mesh.cells]


def plot_mesh(ax, mesh: Mesh, nodes: np.ndarray | None = None, **kw) -> None:
    from matplotlib.collections import LineCollection

    style = {"colors": GREY, "linewidths": 0.4}
    style.update(kw)
    ax.add_collection(LineCollection(element_outlines(mesh, nodes), **style))
    ax.autoscale_view()


def contour(ax, mesh: Mesh, values: np.ndarray, nodes: np.ndarray | None = None, levels=21, **kw):
    style = {"cmap": "viridis"}
    style.update(kw)
    return ax.tricontourf(triangulation(mesh, nodes), values, levels=levels, **style)
