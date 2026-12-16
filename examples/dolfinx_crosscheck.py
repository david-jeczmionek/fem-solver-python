"""Solve the same discrete problems with femsolver and with DOLFINx, and compare.

Each case passes the femsolver mesh (nodes and cells) to DOLFINx, so both codes
solve on the same cells with the same polynomial space:

    T3 = Lagrange P1, T6 = Lagrange P2, Q4 = Lagrange Q1, Q9 = Lagrange Q2,
    Q8 = serendipity S2 (the same 8-dimensional space; DOLFINx uses integral
    moments as edge dofs, so only quantities that do not depend on the basis
    are compared).

Cases: the fully clamped cantilever (plane stress) on rectangles and on the
trapezoids of the distorted-mesh study, and the plane-strain Lamé cylinder
with curved (P2-geometry) T6 cells. Compared: the compliance f . u (twice the
strain energy) and one displacement at a node. On non-affine cells (the
trapezoids, the curved triangles) DOLFINx is told to use the femsolver
quadrature (the same Gauss rules), so the two discrete problems are the same
there too.

Runs in the DOLFINx image, with femsolver from the working tree:

    make dolfinx

(``docker run`` of dolfinx/dolfinx:v0.10.0 with --network none, see the Makefile).

Writes results/dolfinx_crosscheck.json.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import basix
import basix.ufl
import dolfinx
import dolfinx.fem.petsc
import numpy as np
import scipy
import ufl
from dolfinx import fem
from dolfinx import mesh as dmesh
from mpi4py import MPI
from petsc4py import PETSc

from femsolver import problems
from femsolver.mesh import _remove_unused

ROOT = Path(__file__).resolve().parents[1]
CANTILEVER = dict(ny=4, L=8.0, D=1.0)
DOLFINX_NAME = {
    "T3": "Lagrange P1",
    "T6": "Lagrange P2",
    "Q4": "Lagrange Q1",
    "Q9": "Lagrange Q2",
    "Q8": "serendipity S2",
}
CYLINDER = dict(n_r=8, n_theta=16)


def space_and_mesh(mesh):
    """DOLFINx mesh and vector space for a femsolver mesh, plus the quadrature degree to use.

    The quadrature degree selects the same rule as femsolver: Gauss n x n on quadrilaterals
    (DOLFINx uses (degree + 2) // 2 points per direction), the 1- and 3-point rules on triangles.
    """
    et = mesh.element
    if et.family == "tri":
        cell = "triangle"
        geo_order = et.order
        # DOLFINx P2 triangle: vertices, then the mid-sides opposite vertices 0, 1, 2
        cells = mesh.cells[:, :3] if et.order == 1 else mesh.cells[:, [0, 1, 2, 4, 5, 3]]
        family = "Lagrange"
        qdeg = et.order
    else:
        cell = "quadrilateral"
        geo_order = 1  # the quadrilateral geometry is bilinear for every femsolver quad here
        cells = mesh.cells[:, [0, 1, 3, 2]]  # DOLFINx: tensor-product vertex order
        family = "serendipity" if et.name == "Q8" else "Lagrange"
        qdeg = 2 * et.order
    nodes, cells = _remove_unused(mesh.nodes, cells)
    coord = basix.ufl.element("Lagrange", cell, geo_order, shape=(2,))
    domain = dmesh.create_mesh(MPI.COMM_WORLD, cells.astype(np.int64), ufl.Mesh(coord), nodes)
    if family == "serendipity":
        el = basix.ufl.element(
            basix.ElementFamily.serendipity,
            cell,
            2,
            lagrange_variant=basix.LagrangeVariant.legendre,
            dpc_variant=basix.DPCVariant.legendre,
            shape=(2,),
        )
    else:
        el = basix.ufl.element("Lagrange", cell, et.order, shape=(2,))
    return domain, fem.functionspace(domain, el), qdeg


def energy_form(V, D, qdeg, thickness):
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)

    def voigt(w):
        e = ufl.sym(ufl.grad(w))
        return ufl.as_vector([e[0, 0], e[1, 1], 2 * e[0, 1]])

    Dm = ufl.as_matrix(D.tolist())
    dx = ufl.Measure("dx", domain=V.mesh, metadata={"quadrature_degree": qdeg})
    return ufl.dot(Dm * voigt(u), voigt(v)) * thickness * dx


def boundary(domain, marker, tag=1):
    fdim = domain.topology.dim - 1
    facets = dmesh.locate_entities_boundary(domain, fdim, marker)
    order = np.argsort(facets)
    tags = dmesh.meshtags(domain, fdim, facets[order], np.full(facets.size, tag, np.int32))
    return facets, ufl.Measure(
        "ds", domain=domain, subdomain_data=tags, metadata={"quadrature_degree": 7}
    )


def solve(a, L, bcs, V):
    problem = dolfinx.fem.petsc.LinearProblem(
        a,
        L,
        bcs=bcs,
        petsc_options_prefix="xcheck_",
        petsc_options={
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
        },
    )
    return problem.solve()


def value_at(u, point) -> np.ndarray:
    domain = u.function_space.mesh
    p = np.array([[point[0], point[1], 0.0]])
    tree = dolfinx.geometry.bb_tree(domain, domain.topology.dim)
    cand = dolfinx.geometry.compute_collisions_points(tree, p)
    cells = dolfinx.geometry.compute_colliding_cells(domain, cand, p)
    return np.asarray(u.eval(p, np.array([cells.links(0)[0]], dtype=np.int32))).reshape(-1)


def cantilever_case(element: str, offset: float) -> dict:
    c = CANTILEVER
    pr = problems.cantilever(
        element, c["ny"], L=c["L"], D=c["D"], clamp="full", trapezoid_offset=offset
    )
    mat, ex = pr.model.material, pr.exact
    tip = problems.node_at(pr.mesh, (c["L"], 0.5 * c["D"]))
    fs_compliance = float(pr.solution.load @ pr.solution.u_flat)
    fs_tip = float(pr.solution.displacement[tip, 1])

    domain, V, qdeg = space_and_mesh(pr.mesh)
    # end traction: quadratic in y, fitted exactly through three points of the exact stress
    ys = np.array([-0.5, 0.0, 0.5]) * c["D"]
    s = ex.stress(np.column_stack([np.full(3, c["L"]), ys]))
    cx, cy = np.polyfit(ys, s[:, 0], 2), np.polyfit(ys, s[:, 2], 2)
    y = ufl.SpatialCoordinate(domain)[1]
    t = ufl.as_vector([cx[0] * y**2 + cx[1] * y + cx[2], cy[0] * y**2 + cy[1] * y + cy[2]])
    _, ds = boundary(domain, lambda x: np.isclose(x[0], c["L"]))
    v = ufl.TestFunction(V)
    L_form = ufl.dot(t, v) * mat.thickness * ds(1)
    root, _ = boundary(domain, lambda x: np.isclose(x[0], 0.0))
    dofs = fem.locate_dofs_topological(V, domain.topology.dim - 1, root)
    bc = fem.dirichletbc(fem.Function(V), dofs)  # a zero Function: S2 has moment dofs
    uh = solve(energy_form(V, mat.D, qdeg, mat.thickness), L_form, [bc], V)
    dx_compliance = fem.assemble_scalar(fem.form(ufl.dot(t, uh) * mat.thickness * ds(1)))
    dx_tip = float(value_at(uh, (c["L"], 0.5 * c["D"]))[1])
    return {
        "problem": "cantilever, fully clamped",
        "mesh": f"{'trapezoids' if offset else 'rectangles'} {8 * c['ny']} x {c['ny']}",
        "element": element,
        "dolfinx_element": DOLFINX_NAME[element],
        "n_dofs_femsolver": pr.model.n_dofs,
        "n_dofs_dolfinx": V.dofmap.index_map.size_global * V.dofmap.index_map_bs,
        "compliance_femsolver": fs_compliance,
        "compliance_dolfinx": float(dx_compliance),
        "displacement": "v at (L, D/2)",
        "displacement_femsolver": fs_tip,
        "displacement_dolfinx": dx_tip,
    }


def cylinder_case() -> dict:
    c = CYLINDER
    pr = problems.thick_cylinder("T6", c["n_r"], c["n_theta"])
    mat, ex = pr.model.material, pr.exact
    node = problems.node_at(pr.mesh, (ex.a, 0.0))
    domain, V, qdeg = space_and_mesh(pr.mesh)
    n = ufl.FacetNormal(domain)
    v = ufl.TestFunction(V)
    _, ds = boundary(domain, lambda x: np.isclose(np.hypot(x[0], x[1]), ex.a))
    L_form = -ex.p * ufl.dot(n, v) * mat.thickness * ds(1)
    fdim = domain.topology.dim - 1
    bcs = []
    for comp, axis in ((0, 0), (1, 1)):
        facets = dmesh.locate_entities_boundary(
            domain, fdim, lambda x, k=axis: np.isclose(x[k], 0.0)
        )
        dofs = fem.locate_dofs_topological(V.sub(comp), fdim, facets)
        bcs.append(fem.dirichletbc(PETSc.ScalarType(0.0), dofs, V.sub(comp)))
    uh = solve(energy_form(V, mat.D, qdeg, mat.thickness), L_form, bcs, V)
    dx_compliance = fem.assemble_scalar(fem.form(-ex.p * ufl.dot(n, uh) * mat.thickness * ds(1)))
    return {
        "problem": "Lamé cylinder, plane strain, curved T6 (P2 geometry)",
        "mesh": f"{c['n_r']} x {c['n_theta']}",
        "element": "T6",
        "dolfinx_element": DOLFINX_NAME["T6"],
        "n_dofs_femsolver": pr.model.n_dofs,
        "n_dofs_dolfinx": V.dofmap.index_map.size_global * V.dofmap.index_map_bs,
        "compliance_femsolver": float(pr.solution.load @ pr.solution.u_flat),
        "compliance_dolfinx": float(dx_compliance),
        "displacement": "u_r at (a, 0)",
        "displacement_femsolver": float(pr.solution.displacement[node, 0]),
        "displacement_dolfinx": float(value_at(uh, (ex.a, 0.0))[0]),
    }


def main() -> None:
    rows = []
    for offset in (0.0, 0.25):
        for el in ("T3", "Q4", "T6", "Q8", "Q9"):
            rows.append(cantilever_case(el, offset))
    rows.append(cylinder_case())
    for r in rows:
        for q in ("compliance", "displacement"):
            a, b = r[f"{q}_femsolver"], r[f"{q}_dolfinx"]
            r[f"{q}_rel_diff"] = abs(a - b) / abs(b)
        print(
            r["mesh"],
            r["element"],
            f"{r['compliance_rel_diff']:.1e}",
            f"{r['displacement_rel_diff']:.1e}",
        )
    out = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "dolfinx": dolfinx.__version__,
            "basix": basix.__version__,
            "petsc": ".".join(map(str, PETSc.Sys.getVersion())),
            "machine": platform.machine(),
            "date": time.strftime("%Y-%m-%d"),
        },
        "description": __doc__.split("\n\n")[0],
        "rows": rows,
    }
    path = ROOT / "results" / "dolfinx_crosscheck.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
