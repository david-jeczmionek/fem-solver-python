"""2D meshes and structured (mapped) mesh generators.

Every generator builds a structured grid on the parameter square [0, 1]^2 and
pushes it through a mapping. Quadratic elements get their mid-side nodes from
the same mapping, so on curved boundaries (a hole, a cylinder wall) those nodes
lie on the true curve and the element edges are isoparametric arcs. That is
what lets T6/Q8 keep their convergence order on curved domains.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .elements import ElementType, get_element

Predicate = Callable[[np.ndarray], np.ndarray]
Mapping = Callable[[np.ndarray], np.ndarray]


@dataclass
class Mesh:
    """Unstructured 2D mesh of a single element type.

    ``cells`` hold node indices in the element's reference ordering, oriented
    counter-clockwise (positive Jacobian).
    """

    nodes: np.ndarray
    cells: np.ndarray
    element: ElementType

    def __post_init__(self) -> None:
        self.nodes = np.asarray(self.nodes, dtype=float)
        self.cells = np.asarray(self.cells, dtype=np.int64)
        self.element = get_element(self.element)
        if self.nodes.ndim != 2 or self.nodes.shape[1] != 2:
            raise ValueError("nodes must be an (n, 2) array")
        if self.cells.ndim != 2 or self.cells.shape[1] != self.element.n_nodes:
            raise ValueError(f"{self.element.name} cells need {self.element.n_nodes} nodes each")

    @property
    def n_nodes(self) -> int:
        return self.nodes.shape[0]

    @property
    def n_cells(self) -> int:
        return self.cells.shape[0]

    def cell_coords(self) -> np.ndarray:
        return self.nodes[self.cells]

    def nodes_where(self, predicate: Predicate) -> np.ndarray:
        """Indices of nodes whose coordinates satisfy ``predicate(x) -> bool array``."""
        return np.flatnonzero(predicate(self.nodes))

    def boundary_edges(self) -> np.ndarray:
        """Edges that belong to exactly one cell, oriented with the domain on their left."""
        local = np.array(self.element.edges)  # (n_edges, 2 or 3)
        edges = self.cells[:, local].reshape(-1, local.shape[1])
        key = np.sort(edges[:, :2], axis=1)
        _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        return edges[counts[inverse.ravel()] == 1]

    def edges_where(self, predicate: Predicate) -> np.ndarray:
        """Boundary edges whose nodes all satisfy ``predicate``."""
        edges = self.boundary_edges()
        ok = predicate(self.nodes[edges.ravel()]).reshape(edges.shape)
        return edges[ok.all(axis=1)]

    def corner_edge_lengths(self) -> np.ndarray:
        nc = self.element.n_corners
        X = self.cell_coords()[:, :nc]
        return np.linalg.norm(X - np.roll(X, -1, axis=1), axis=2)

    def size(self) -> float:
        """Largest straight corner-to-corner edge length.

        Not the h of the convergence studies: those use the mean cell side,
        ``femsolver.convergence.cell_size``.
        """
        return float(self.corner_edge_lengths().max())

    def area(self) -> float:
        from .solid2d import integrate

        return float(integrate(self, lambda x: np.ones(x.shape[0])))


def _remove_unused(nodes: np.ndarray, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    used = np.unique(cells)
    remap = -np.ones(nodes.shape[0], dtype=np.int64)
    remap[used] = np.arange(used.size)
    return nodes[used], remap[cells]


def _fix_orientation(nodes: np.ndarray, cells: np.ndarray, etype: ElementType) -> np.ndarray:
    """Reorder any clockwise cell so that its Jacobian is positive."""
    centre = etype.nodes.mean(axis=0, keepdims=True)
    dN = etype.dN(centre)[0]  # (nen, 2)
    J = np.einsum("eai,aj->eij", nodes[cells], dN)
    flip = np.linalg.det(J) < 0
    if flip.any():
        cells = cells.copy()
        cells[flip] = cells[flip][:, list(etype.reverse)]
    return cells


def geometric_breaks(n: int, ratio: float = 1.0) -> np.ndarray:
    """n + 1 points on [0, 1] whose interval lengths form a geometric series.

    ``ratio`` is (last interval) / (first interval); ratio > 1 clusters
    elements at 0, which is where the generators below put stress raisers.
    """
    if n < 1:
        raise ValueError("need at least one interval")
    if n == 1 or np.isclose(ratio, 1.0):
        return np.linspace(0.0, 1.0, n + 1)
    q = ratio ** (1.0 / (n - 1))
    sizes = q ** np.arange(n)
    return np.concatenate([[0.0], np.cumsum(sizes) / sizes.sum()])


def structured_grid(
    s_breaks: np.ndarray, t_breaks: np.ndarray, element: str | ElementType
) -> tuple[np.ndarray, np.ndarray]:
    """Parameter-space node coordinates and cells for a grid of quads or triangles.

    Triangles come from splitting every quad along its (0,0)-(1,1) diagonal.
    """
    et = get_element(element)
    s_breaks = np.asarray(s_breaks, dtype=float)
    t_breaks = np.asarray(t_breaks, dtype=float)
    ns, nt = s_breaks.size - 1, t_breaks.size - 1
    if et.order == 1:
        s, t, step = s_breaks, t_breaks, 1
    else:
        s = np.empty(2 * ns + 1)
        s[0::2], s[1::2] = s_breaks, 0.5 * (s_breaks[:-1] + s_breaks[1:])
        t = np.empty(2 * nt + 1)
        t[0::2], t[1::2] = t_breaks, 0.5 * (t_breaks[:-1] + t_breaks[1:])
        step = 2
    S, T = np.meshgrid(s, t, indexing="xy")
    params = np.column_stack([S.ravel(), T.ravel()])
    row = s.size

    I, J = np.meshgrid(np.arange(ns) * step, np.arange(nt) * step, indexing="xy")
    I, J = I.ravel(), J.ravel()

    def n(di: int, dj: int) -> np.ndarray:
        return (J + dj) * row + (I + di)

    if et.order == 1:
        a, b, c, d = n(0, 0), n(1, 0), n(1, 1), n(0, 1)
        if et.family == "quad":
            cells = np.column_stack([a, b, c, d])
        else:
            cells = np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    else:
        a, b, c, d = n(0, 0), n(2, 0), n(2, 2), n(0, 2)
        ab, bc, cd, da, ce = n(1, 0), n(2, 1), n(1, 2), n(0, 1), n(1, 1)
        if et.family == "quad":
            cells = np.column_stack(
                [a, b, c, d, ab, bc, cd, da] + ([ce] if et.n_nodes == 9 else [])
            )
        else:
            cells = np.vstack(
                [
                    np.column_stack([a, b, c, ab, bc, ce]),
                    np.column_stack([a, c, d, ce, cd, da]),
                ]
            )
    return params, cells


def mapped_mesh(
    mapping: Mapping,
    s_breaks: np.ndarray,
    t_breaks: np.ndarray,
    element: str | ElementType,
) -> Mesh:
    """Mesh of the image of [0, 1]^2 under ``mapping((k, 2) params) -> (k, 2) coords``."""
    et = get_element(element)
    params, cells = structured_grid(s_breaks, t_breaks, et)
    nodes = np.asarray(mapping(params), dtype=float)
    nodes, cells = _remove_unused(nodes, cells)
    return Mesh(nodes, _fix_orientation(nodes, cells, et), et)


def merge(meshes: list[Mesh], tol: float = 1e-9) -> Mesh:
    """Join meshes of the same element type, fusing nodes closer than ``tol``."""
    et = meshes[0].element
    if any(m.element.name != et.name for m in meshes):
        raise ValueError("all meshes must use the same element type")
    nodes = np.vstack([m.nodes for m in meshes])
    offsets = np.cumsum([0] + [m.n_nodes for m in meshes[:-1]])
    cells = np.vstack([m.cells + o for m, o in zip(meshes, offsets)])
    pairs = cKDTree(nodes).query_pairs(tol, output_type="ndarray")
    n = nodes.shape[0]
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    first = np.full(label.max() + 1, n)
    np.minimum.at(first, label, np.arange(n))
    return Mesh(nodes[first], label[cells], et)


def to_quadratic(mesh: Mesh, target: str | None = None) -> Mesh:
    """Add straight mid-side nodes: T3 -> T6, Q4 -> Q8, or Q4 -> Q9 with ``target="Q9"``.

    A Q9 centre node goes to the centre of the bilinear map of the corners, so
    the Q9 geometry is the bilinear quadrilateral itself.
    """
    et = mesh.element
    if et.order != 1:
        raise ValueError("mesh is already quadratic")
    target_et = get_element(target or ("T6" if et.family == "tri" else "Q8"))
    if target_et.family != et.family or target_et.order != 2:
        raise ValueError(f"cannot turn a {et.name} mesh into {target_et.name}")
    local = np.array(et.edges)
    edges = mesh.cells[:, local]  # (m, n_edges, 2)
    key = np.sort(edges.reshape(-1, 2), axis=1)
    uniq, inverse = np.unique(key, axis=0, return_inverse=True)
    mids = 0.5 * (mesh.nodes[uniq[:, 0]] + mesh.nodes[uniq[:, 1]])
    mid_ids = mesh.n_nodes + inverse.reshape(mesh.n_cells, -1)
    nodes, cells = np.vstack([mesh.nodes, mids]), np.hstack([mesh.cells, mid_ids])
    if target_et.n_nodes == 9:
        centres = mesh.nodes[mesh.cells].mean(axis=1)
        ids = nodes.shape[0] + np.arange(mesh.n_cells)
        nodes, cells = np.vstack([nodes, centres]), np.column_stack([cells, ids])
    return Mesh(nodes, cells, target_et)


def split_quads(mesh: Mesh) -> Mesh:
    """Split every Q4 along its 0-2 diagonal into two T3."""
    if mesh.element.n_nodes != 4:
        raise ValueError("split_quads expects a Q4 or QM6 mesh")
    c = mesh.cells
    tris = np.vstack([c[:, [0, 1, 2]], c[:, [0, 2, 3]]])
    return Mesh(mesh.nodes.copy(), tris, "T3")


# --------------------------------------------------------------------------
# Generators
# --------------------------------------------------------------------------


def rectangle(
    lx: float,
    ly: float,
    nx: int,
    ny: int,
    element: str = "Q4",
    origin: tuple[float, float] = (0.0, 0.0),
) -> Mesh:
    """Uniform nx x ny grid on [x0, x0 + lx] x [y0, y0 + ly]."""
    x0, y0 = origin

    def mapping(p: np.ndarray) -> np.ndarray:
        return np.column_stack([x0 + lx * p[:, 0], y0 + ly * p[:, 1]])

    return mapped_mesh(mapping, np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1), element)


def annulus_sector(
    r_in: float,
    r_out: float,
    n_r: int,
    n_theta: int,
    element: str = "Q8",
    angle: float = 0.5 * np.pi,
    radial_ratio: float = 1.0,
) -> Mesh:
    """Sector r_in <= r <= r_out, 0 <= theta <= angle (thick cylinder cross-section)."""

    def mapping(p: np.ndarray) -> np.ndarray:
        r = r_in + (r_out - r_in) * p[:, 0]
        th = angle * p[:, 1]
        return np.column_stack([r * np.cos(th), r * np.sin(th)])

    return mapped_mesh(
        mapping, geometric_breaks(n_r, radial_ratio), np.linspace(0, 1, n_theta + 1), element
    )


def trapezoidal_rectangle(
    lx: float,
    ly: float,
    nx: int,
    ny: int,
    element: str = "Q4",
    origin: tuple[float, float] = (0.0, 0.0),
    offset: float = 0.25,
) -> Mesh:
    """nx x ny grid on the rectangle whose cells are all trapezoids, at every refinement.

    Each interior grid line y = const is moved up or down by ``offset`` times
    the cell height, alternating from node to node and from line to line
    ((-1)^(i + j)), so every cell keeps its two vertical sides but has top and
    bottom edges that are not parallel. Halving the cells does not make them
    tend to parallelograms, which is the mesh sequence on which serendipity
    elements lose an order (Arnold, Boffi and Falk 2002). Quadratic elements
    get straight mid-side nodes (and a bilinear centre node for Q9).
    """
    if ny < 2:
        raise ValueError("need ny >= 2 for interior grid lines to move")
    if not 0 <= offset < 0.5:
        raise ValueError("offset must be in [0, 0.5) so that cells stay convex")
    et = get_element(element)
    x0, y0 = origin
    i, j = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), indexing="xy")
    hy = ly / ny
    shift = np.where((j > 0) & (j < ny), (-1.0) ** (i + j) * offset * hy, 0.0)
    nodes = np.column_stack([(x0 + lx * i / nx).ravel(), (y0 + j * hy + shift).ravel()])
    a = (j[:-1, :-1] * (nx + 1) + i[:-1, :-1]).ravel()
    quads = np.column_stack([a, a + 1, a + nx + 2, a + nx + 1])
    linear = "QM6" if et.name == "QM6" else "Q4"
    m = Mesh(nodes, quads, linear)
    if et.family == "tri":
        m = split_quads(m)
    if et.order == 2:
        m = to_quadratic(m, et.name)
    return m


def plate_with_hole(
    radius: float,
    half_width: float,
    half_height: float | None = None,
    n_arc: int = 8,
    n_radial: int = 12,
    element: str = "Q8",
    radial_ratio: float | None = None,
) -> Mesh:
    """Quarter of a rectangular plate [0, W] x [0, H] with a centred hole of radius a.

    Two mapped blocks meet on the ray through the plate corner. Each block maps
    the hole arc linearly onto one outer edge; ``n_arc`` elements per block run
    along the arc and ``n_radial`` from the hole to the edge, graded towards the
    hole by ``radial_ratio`` (outer element size / inner element size). With
    ``radial_ratio=None`` the grading is chosen so that the first ring of
    elements at the hole is roughly square, which is where the stress
    concentration needs well-shaped elements.
    """
    a, W = radius, half_width
    H = W if half_height is None else half_height
    if not 0 < a < min(W, H):
        raise ValueError("hole radius must be smaller than the plate half-dimensions")
    th_c = np.arctan2(H, W)
    if radial_ratio is None:
        radial_ratio = _square_first_ring_ratio(a * th_c / n_arc / (W - a), n_radial)
    s_breaks = geometric_breaks(n_radial, radial_ratio)
    t_breaks = np.linspace(0.0, 1.0, n_arc + 1)

    def lower(p: np.ndarray) -> np.ndarray:
        s, t = p[:, :1], p[:, 1]
        th = t * th_c
        arc = a * np.column_stack([np.cos(th), np.sin(th)])
        edge = np.column_stack([np.full_like(t, W), t * H])
        return (1 - s) * arc + s * edge

    def upper(p: np.ndarray) -> np.ndarray:
        s, t = p[:, :1], p[:, 1]
        th = th_c + t * (0.5 * np.pi - th_c)
        arc = a * np.column_stack([np.cos(th), np.sin(th)])
        edge = np.column_stack([(1 - t) * W, np.full_like(t, H)])
        return (1 - s) * arc + s * edge

    blocks = [mapped_mesh(f, s_breaks, t_breaks, element) for f in (lower, upper)]
    return merge(blocks, tol=1e-9 * W)


def _square_first_ring_ratio(first_fraction: float, n: int) -> float:
    """Grading ratio whose first geometric interval is ``first_fraction`` of the total."""
    if n == 1 or first_fraction >= 1.0 / n:
        return 1.0
    lo, hi = 1.0 + 1e-12, 10.0
    while (hi - 1.0) / (hi**n - 1.0) > first_fraction:
        hi *= 2.0
    for _ in range(200):
        q = 0.5 * (lo + hi)
        if (q - 1.0) / (q**n - 1.0) > first_fraction:
            lo = q
        else:
            hi = q
    return float(q ** (n - 1))


def patch_mesh(element: str = "Q4") -> Mesh:
    """Distorted five-element patch (MacNeal & Harder 1985) on [0, 0.24] x [0, 0.12].

    Triangles come from splitting the quads; quadratic elements get straight
    mid-side nodes. The patch test must hold on this mesh for every element.
    """
    nodes = np.array(
        [
            [0.0, 0.0],
            [0.24, 0.0],
            [0.24, 0.12],
            [0.0, 0.12],
            [0.04, 0.02],
            [0.18, 0.03],
            [0.16, 0.08],
            [0.08, 0.08],
        ]
    )
    quads = np.array([[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7], [4, 5, 6, 7]])
    et = get_element(element)
    m = Mesh(nodes, quads, "QM6" if et.name == "QM6" else "Q4")
    if et.family == "tri":
        m = split_quads(m)
    if et.order == 2:
        m = to_quadratic(m, et.name)
    return m
