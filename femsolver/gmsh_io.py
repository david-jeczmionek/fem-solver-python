"""Reader for 2D Gmsh meshes (.msh, ASCII formats 2.2 and 4.1).

Cells of one type become a ``Mesh``: 3-node and 6-node triangles (T3, T6),
4-node, 8-node and 9-node quadrilaterals (Q4, Q8, Q9). Gmsh numbers the nodes
of these elements as ``femsolver.elements`` does (corners counter-clockwise,
then mid-sides of edges 0-1, 1-2, ..., then the centre), so cells are copied
as they are; cells with a negative Jacobian are reordered.

Physical groups come back by name (or by number for unnamed groups):

* a physical curve gives the mesh's boundary edges that lie on it, oriented
  with the domain on their left as ``Mesh.boundary_edges`` returns them, ready
  for ``Solid2D.traction_load``;
* every physical group gives the set of nodes on it, for Dirichlet conditions;
* a physical surface also gives its cell indices.

Only geometry in the plane z = 0 is accepted.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .elements import get_element
from .mesh import Mesh, _fix_orientation, _remove_unused

CELL_TYPES = {2: "T3", 9: "T6", 3: "Q4", 16: "Q8", 10: "Q9"}
LINE_TYPES = {1: 2, 8: 3}  # Gmsh type -> nodes per edge
# Dimension of the lower-order Gmsh element types, for format 2.2 (4.1 states it per block).
GMSH_DIM = {15: 0, 1: 1, 8: 1, 26: 1, 27: 1, 28: 1, 2: 2, 3: 2, 9: 2, 10: 2, 16: 2, 20: 2}
GMSH_DIM |= {21: 2, 22: 2, 23: 2, 24: 2, 25: 2, 4: 3, 5: 3, 6: 3, 7: 3, 11: 3, 12: 3, 13: 3}
GMSH_DIM |= {14: 3, 17: 3, 18: 3, 19: 3}


@dataclass
class MshData:
    mesh: Mesh
    edges: dict[str, np.ndarray] = field(default_factory=dict)
    nodes: dict[str, np.ndarray] = field(default_factory=dict)
    cells: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class _Block:
    dim: int
    gtype: int
    conn: np.ndarray  # (k, nodes per element), Gmsh node tags
    physical: list[int]


def _sections(text: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("$") and not line.startswith("$End"):
            name, body = line[1:], []
            i += 1
            while lines[i].strip() != f"$End{name}":
                body.append(lines[i])
                i += 1
            out[name] = body
        i += 1
    return out


def _physical_names(body: list[str]) -> dict[tuple[int, int], str]:
    names = {}
    for line in body[1 : 1 + int(body[0])]:
        dim, tag, name = shlex.split(line)
        names[(int(dim), int(tag))] = name
    return names


def _read_v2(sec: dict[str, list[str]]) -> tuple[dict[int, np.ndarray], list[_Block]]:
    body = sec["Nodes"]
    n = int(body[0])
    rows = np.array([line.split() for line in body[1 : 1 + n]], dtype=float)
    coords = dict(zip(rows[:, 0].astype(int), rows[:, 1:4]))
    blocks: dict[tuple[int, int], list[list[int]]] = {}
    body = sec["Elements"]
    for line in body[1 : 1 + int(body[0])]:
        v = [int(t) for t in line.split()]
        gtype, ntags = v[1], v[2]
        phys = v[3] if ntags > 0 else 0
        blocks.setdefault((gtype, phys), []).append(v[3 + ntags :])
    out = []
    for (gtype, phys), conn in blocks.items():
        if gtype not in GMSH_DIM:
            raise ValueError(f"unknown Gmsh element type {gtype}")
        dim = GMSH_DIM[gtype]
        out.append(_Block(dim, gtype, np.array(conn, dtype=np.int64), [phys] if phys else []))
    return coords, out


def _read_v4(sec: dict[str, list[str]]) -> tuple[dict[int, np.ndarray], list[_Block]]:
    entity_phys: dict[tuple[int, int], list[int]] = {}
    if "Entities" in sec:
        body = sec["Entities"]
        counts = [int(t) for t in body[0].split()]
        row = 1
        for dim, count in enumerate(counts):
            for line in body[row : row + count]:
                v = line.split()
                tag = int(v[0])
                k = 4 if dim == 0 else 7  # tag, x, y, z or tag, bounding box
                n_phys = int(v[k])
                entity_phys[(dim, tag)] = [int(t) for t in v[k + 1 : k + 1 + n_phys]]
            row += count
    coords: dict[int, np.ndarray] = {}
    body = sec["Nodes"]
    n_blocks = int(body[0].split()[0])
    row = 1
    for _ in range(n_blocks):
        _, _, parametric, k = (int(t) for t in body[row].split())
        if parametric:
            raise ValueError("parametric node coordinates are not supported")
        tags = [int(t) for t in body[row + 1 : row + 1 + k]]
        xyz = np.array([line.split()[:3] for line in body[row + 1 + k : row + 1 + 2 * k]], float)
        coords.update(zip(tags, xyz))
        row += 1 + 2 * k
    blocks = []
    body = sec["Elements"]
    n_blocks = int(body[0].split()[0])
    row = 1
    for _ in range(n_blocks):
        dim, tag, gtype, k = (int(t) for t in body[row].split())
        conn = np.array([line.split()[1:] for line in body[row + 1 : row + 1 + k]], np.int64)
        blocks.append(_Block(dim, gtype, conn, entity_phys.get((dim, tag), [])))
        row += 1 + k
    return coords, blocks


def read_msh(path: str | Path) -> MshData:
    """Read a 2D ASCII .msh file (format 2.2 or 4.1)."""
    sec = _sections(Path(path).read_text())
    version, file_type = sec["MeshFormat"][0].split()[:2]
    if file_type != "0":
        raise ValueError("binary .msh files are not supported; save as ASCII")
    major = version.split(".")[0]
    if major == "2":
        coords, blocks = _read_v2(sec)
    elif major == "4":
        coords, blocks = _read_v4(sec)
    else:
        raise ValueError(f"unsupported .msh format {version}")
    names = _physical_names(sec["PhysicalNames"]) if "PhysicalNames" in sec else {}

    if any(b.dim == 3 for b in blocks):
        raise ValueError("volume elements found: only 2D meshes are supported")
    cell_blocks = [b for b in blocks if b.dim == 2]
    kinds = {b.gtype for b in cell_blocks}
    unknown = kinds - set(CELL_TYPES)
    if unknown:
        raise ValueError(f"unsupported Gmsh surface element type(s) {sorted(unknown)}")
    if len(kinds) != 1:
        raise ValueError(f"need exactly one surface element type, found {sorted(kinds)}")
    et = CELL_TYPES[kinds.pop()]

    tags = np.array(sorted(coords), dtype=np.int64)
    xyz = np.array([coords[t] for t in tags])
    if np.abs(xyz[:, 2]).max() > 1e-12 * max(1.0, np.abs(xyz).max()):
        raise ValueError("the mesh is not in the plane z = 0")
    index = {int(t): i for i, t in enumerate(tags)}
    renum = np.vectorize(index.__getitem__, otypes=[np.int64])

    def nodes_of(conn: np.ndarray) -> np.ndarray:
        return renum(conn) if conn.size else conn

    # Format 2.2 repeats a cell once per physical surface it belongs to: keep the first copy.
    raw = np.vstack([nodes_of(b.conn) for b in cell_blocks])
    _, first, inverse = np.unique(
        np.sort(raw, axis=1), axis=0, return_index=True, return_inverse=True
    )
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    cell_id = rank[inverse.ravel()]  # cell index of every row of ``raw``
    used = np.unique(raw)
    nodes, cells = _remove_unused(xyz[:, :2], raw[first[order]])
    remap = -np.ones(tags.size, dtype=np.int64)
    remap[used] = np.arange(used.size)
    mesh = Mesh(nodes, _fix_orientation(nodes, cells, get_element(et)), et)

    data = MshData(mesh)
    boundary = mesh.boundary_edges()
    bkey = {tuple(sorted(e[:2])): i for i, e in enumerate(boundary)}
    offset = 0
    for b in blocks:
        group_nodes = remap[nodes_of(b.conn).ravel()]
        for phys in b.physical:
            name = names.get((b.dim, phys), str(phys))
            node_set = group_nodes[group_nodes >= 0]
            data.nodes[name] = np.union1d(data.nodes.get(name, []), node_set).astype(np.int64)
            if b.dim == 1 and b.gtype in LINE_TYPES:
                ends = remap[nodes_of(b.conn[:, :2])]
                idx = [bkey.get(tuple(sorted(e))) for e in ends]
                if any(i is None for i in idx):
                    raise ValueError(f"physical curve '{name}' is not on the mesh boundary")
                prev = data.edges.get(name, np.empty((0, boundary.shape[1]), np.int64))
                data.edges[name] = np.vstack([prev, boundary[idx]])
            elif b.dim == 2:
                ids = cell_id[offset : offset + b.conn.shape[0]]
                data.cells[name] = np.union1d(data.cells.get(name, []), ids).astype(np.int64)
        if b.dim == 2:
            offset += b.conn.shape[0]
    return data
