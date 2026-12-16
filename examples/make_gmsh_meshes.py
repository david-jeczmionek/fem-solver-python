"""Write the Gmsh test meshes in tests/meshes/ (needs the gmsh Python module).

Quarter of a 10 x 10 plate with a hole of radius 1, as T3, T6, Q4, Q8 and Q9
meshes in .msh format 4.1, plus the T6 mesh again in format 2.2. Physical
curves: hole, bottom (y = 0), right (x = 5), top (y = 5), left (x = 0);
physical surface: plate. Run where gmsh is installed, for example in the
dolfinx image:

    docker run --rm --network none -v "$PWD":/work -w /work dolfinx/dolfinx:v0.10.0 \\
        python3 examples/make_gmsh_meshes.py
"""

from __future__ import annotations

from pathlib import Path

import gmsh

OUT = Path(__file__).resolve().parents[1] / "tests" / "meshes"
A, B = 1.0, 5.0
SIZE_HOLE, SIZE_FAR = 0.3, 1.2


def build(order: int, quads: bool, incomplete: bool) -> None:
    gmsh.clear()
    gmsh.model.add("plate_hole")
    geo = gmsh.model.geo
    c = geo.addPoint(0, 0, 0)
    p1, p2 = geo.addPoint(A, 0, 0, SIZE_HOLE), geo.addPoint(B, 0, 0, SIZE_FAR)
    p3, p4 = geo.addPoint(B, B, 0, SIZE_FAR), geo.addPoint(0, B, 0, SIZE_FAR)
    p5 = geo.addPoint(0, A, 0, SIZE_HOLE)
    curves = {
        "bottom": geo.addLine(p1, p2),
        "right": geo.addLine(p2, p3),
        "top": geo.addLine(p3, p4),
        "left": geo.addLine(p4, p5),
        "hole": geo.addCircleArc(p5, c, p1),
    }
    loop = geo.addCurveLoop(list(curves.values()))
    surface = geo.addPlaneSurface([loop])
    geo.synchronize()
    for name, tag in curves.items():
        gmsh.model.addPhysicalGroup(1, [tag], name=name)
    gmsh.model.addPhysicalGroup(2, [surface], name="plate")
    if quads:
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 3)  # Blossom, full-quad
        gmsh.model.mesh.setRecombine(2, surface)
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1 if incomplete else 0)
    gmsh.model.mesh.generate(2)
    if order == 2:
        gmsh.model.mesh.setOrder(2)


def write(name: str, version: float = 4.1) -> None:
    gmsh.option.setNumber("Mesh.MshFileVersion", version)
    path = OUT / name
    gmsh.write(str(path))
    print(f"wrote {path.relative_to(OUT.parents[1])}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay
    for name, order, quads, incomplete in (
        ("t3", 1, False, False),
        ("t6", 2, False, False),
        ("q4", 1, True, False),
        ("q8", 2, True, True),
        ("q9", 2, True, False),
    ):
        build(order, quads, incomplete)
        write(f"plate_hole_{name}.msh")
        if name == "t6":
            write("plate_hole_t6_v22.msh", 2.2)
    gmsh.finalize()


if __name__ == "__main__":
    main()
