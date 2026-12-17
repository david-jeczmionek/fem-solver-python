# fem-solver-python

[![CI](https://github.com/david-jeczmionek/fem-solver-python/actions/workflows/ci.yml/badge.svg)](https://github.com/david-jeczmionek/fem-solver-python/actions/workflows/ci.yml)

A linear-static finite element (FE) solver written from scratch in numpy and scipy.sparse: 2D and 3D trusses, 2D Euler-Bernoulli frames, and plane stress and plane strain with T3, T6, Q4, Q8, Q9 and QM6 elements. Every result below comes from a committed file in `results/` and is rerun by `make all` (run times under [Quick start](#quick-start)).

| Result | Value | Source |
|---|---|---|
| Closed-form checks inside tolerance | 46 / 46 (43 against the exact solution of the modelled problem, 3 against a related idealisation) | `results/validation.json` |
| Trusses, beams, patch tests (displacements and edge tractions) | error <= 3.5e-13 (relative for beams; scaled by the applied load for truss member forces and patch tests) | `results/validation.json` |
| Energy-norm rate, cantilever, T3 / Q4 / T6 / Q8 (theory 1 / 1 / 2 / 2) | 0.995 / 0.999 / 1.993 / 2.000 | `results/convergence_cantilever.json` |
| L2 (root-mean-square) displacement rate, cantilever, same order (theory 2 / 2 / 3 / 3) | 1.991 / 1.999 / 3.234 / 3.028 (T6: 3.03 at the finest step, [details](docs/results.md#convergence)) | `results/convergence_cantilever.json` |
| Energy-norm rate, cantilever on trapezoids that stay trapezoids, Q8 / Q9 (Arnold, Boffi and Falk: Q8 drops to 1) | 0.97 / 1.96 | `results/distorted_mesh.json` |
| Same discrete problems solved by DOLFINx 0.10 (11 cases: T3, Q4, T6, Q9, and Q8 as serendipity S2, on rectangles, trapezoids and curved cells) | relative difference <= 2.9e-11 | `results/dolfinx_crosscheck.json` |
| Stress concentration factor Kt = sxx(0, a) / s0 of a square plate with a hole, W/a = 40 (plate half-width over hole radius), Q8 48 x 80 mesh (Kirsch: 3) | 3.006 | `results/plate_with_hole.json` |

![Mesh convergence on the cantilever](docs/images/convergence_cantilever.png)

*Relative energy-norm (left) and L2 displacement (right) error against element size h / D (D = beam depth) for the plane-stress cantilever; rates fitted on the three finest meshes.*

## What the numbers say

Tables, figures and the full discussion: [docs/results.md](docs/results.md).

- **Trusses and frames are exact to round-off** (largest error 3.5e-13), and the patch tests pass
  for T3, Q4, T6 and Q8 on the MacNeal-Harder distorted patch.
- **Convergence orders match the a priori estimates** on the cantilever, the Lamé cylinder and the
  plate with a hole. On curved boundaries T6 and Q8 need their mid-side nodes on the arcs to keep
  the L2 order.
- **T3 and Q4 lock in both studies; no element is free of both kinds of locking**
  ([docs/results.md](docs/results.md#locking)).
  - *Shear locking* (bending, element aspect ratio 8, two elements through the depth): T3 and Q4
    reach 0.059 and 0.143 of the exact tip deflection; T6, Q8 and Q9 reach 0.956 to 0.969, QM6
    0.938.
  - *Volumetric locking* (plane-strain Lamé cylinder, error of u_r(a) as nu approaches 0.5): the
    error of T3 and Q4 reaches 0.63 and 0.50 at nu = 0.4999. Q8 and Q9 start from a small error,
    but it grows tenfold for each tenfold step of 0.5 - nu, to 4.1e-4 at nu = 0.4999, about 2,500
    and 1,500 times their error at nu = 0.3. Only QM6's error stops growing: 8.1e-4 from
    nu = 0.499 on.
- **On distorted meshes Q8 loses an order; Q9 and T6 do not.** On trapezoids that stay trapezoids
  under refinement, serendipity Q8 falls to energy rate 0.97 against 1.96 for Q9, as Arnold, Boffi
  and Falk (2002) predict, and DOLFINx's serendipity element gives the same Q8 solution (to
  2.3e-11), so the loss belongs to the element space ([docs/elements.md](docs/elements.md)).
- **Finite plates are not Kirsch plates.** Kt of the square plate falls from 3.360 at W/a = 5 to
  3.006 at W/a = 40; the excess over 3 comes from the finite width, not from the mesh.
- **Nodal stresses at boundaries are the weakest output.** At the inner wall of the Lamé cylinder
  (Q8, 16 x 32 cells), Gauss-point extrapolation leaves hoop and radial stress errors of 1.0e-3
  and 4.1e-3; superconvergent patch recovery (SPR) cuts them to 4.9e-4 and 7.9e-4. The
  Zienkiewicz-Zhu error estimate built on SPR is within 2.6% of the true energy-norm error on the
  finest meshes of all three test problems, for all six elements
  ([docs/recovery.md](docs/recovery.md)).

## Method

- **Elements.** Bars (2D/3D) with `EA/L [c c^T, -c c^T; -c c^T, c c^T]`; frame members with axial and Hermite bending stiffness, rotated to global axes; isoparametric T3, Q4, T6, serendipity Q8 and Lagrange Q9, and QM6 (Q4 plus incompatible modes condensed per element, [`docs/elements.md`](docs/elements.md)) for 2D elasticity with the constitutive matrix `D` for plane stress or plane strain (`femsolver/materials.py`).
- **Quadrature.** Gauss-Legendre on lines and squares; triangle rules of degree 1, 2 and 5 (Dunavant) and collapsed Gauss rules above that. Stiffness uses 1 / 3 / 2x2 / 3x3 points for T3 / T6 / Q4 and QM6 / Q8 and Q9 (full integration, no spurious modes, checked by an eigenvalue test). Error norms use rules several orders higher.
- **Loads.** Consistent nodal loads `f = int N^T t dS` for edge tractions (constant, callable `t(x, n)`, pressure, or an exact stress field `sigma n`) and `f = int N^T b dA` for body forces; member distributed (linear) and concentrated loads for frames.
- **Assembly and solve.** All element matrices of a mesh are built in one `einsum` per quadrature rule and scattered as COO triplets. Dirichlet conditions are applied by partitioning, `K_ff u_f = f_f - K_fc u_c`, solved with SuperLU; reactions are `K u - f` on the constrained dofs. A singular `K_ff` (mechanism or unrestrained rigid-body mode) raises `SingularStiffnessError`. The test looks at the matrix, not the load: an exactly zero pivot, or a condition number estimate (Hager's estimator on the LU factors) above 0.1 / machine epsilon, so rigid-body modes that the load does not excite are found too. The residual is checked as a normwise backward error, `||K u - f|| / (||K|| ||u|| + ||f||)`, which stays at round-off for ill-conditioned but well-posed systems: plane strain up to nu = 0.4999999 solves, while a free body at nu = 0.499999 still raises.
- **Post-processing.** Stresses at Gauss points, extrapolated to nodes with a polynomial fitted through the Gauss values and averaged over elements; von Mises with `sigma_zz = nu (sigma_xx + sigma_yy)` in plane strain; frame diagrams of axial force N, shear V and bending moment M including member loads; energy-norm error from the exact stress field and L2 error from the exact displacement field. The deflected shape of a frame member is the Hermite interpolation of its end displacements: exact along an unloaded member, but exact only at the end nodes of a member that carries a load, because the particular solution of the member load is not added.
- **Meshes.** Structured grids on [0, 1]^2 pushed through a mapping: rectangle, annulus sector, and a two-block quarter plate with a hole; and a rectangle of trapezoids for the distorted-mesh study. Unstructured 2D meshes are read from Gmsh `.msh` files (ASCII formats 2.2 and 4.1, `femsolver/gmsh_io.py`), with physical curves returned as boundary edges oriented for traction loads; the test meshes in `tests/meshes/` were written by Gmsh 4.14 (`make gmsh-meshes`). Quadratic mid-side nodes come from the same mapping, so they sit on the arcs. The hole mesh is graded so the first ring of elements is roughly square. A mesh size h is the side of the square cell with the mean cell area, with two triangles per cell.

## Verification

`tests/test_validation.py` asserts all 46 closed-form checks. The full table, with the finite
element value, the reference, the error and the tolerance of each row, and the set-ups are in
[docs/verification.md](docs/verification.md) (generated into
[`results/validation_table.md`](results/validation_table.md)). The tolerances on the continuum
rows are regression guards set at about 2 to 3 times the discretisation error of the stated mesh;
the convergence rates are the accuracy evidence. The rows marked "reference" compare with a related
problem (the Timoshenko-Goodier support, an infinite plate), so their tolerance covers the known
difference. `tests/test_readme_numbers.py` checks the numbers quoted here and in `docs/` against
the committed `results/*.json`.

![Deformed shapes](docs/images/deformed_shapes.png)

*The Pratt truss of the table with its member forces, a fixed-base portal frame under an eave load and a roof UDL (uniformly distributed load), and the Q8 32 x 4 cantilever coloured by von Mises stress.*

## Quick start

Needs Python 3.11 or newer (`python3 --version`; many systems still ship an older `python3`), about
200 MB of disk for the virtual environment, no GPU, no credentials and no downloads besides the pip
packages. Tested on macOS (Apple M3 Pro) with Python 3.11 and 3.12; CI runs both on Ubuntu.

```bash
git clone https://github.com/david-jeczmionek/fem-solver-python.git
cd fem-solver-python
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
# (or both steps at once: make install, or make install PYTHON=/path/to/python3.11)
make all          # tests + verification + convergence + elements + estimator + plate + structures
make test         # pytest only, about 3 to 5 s warm
make lint         # ruff check and format check
```

Rerunning rewrites the timing and `environment` fields in `results/*.json`. The other values depend on the
numpy, scipy and BLAS builds at round-off level only; on a different build the stored error norms can move
in the 6th digit, which is why `tests/test_convergence.py` compares them at a relative 1e-4. The versions
behind the committed files are in each file's `environment` field.

**Reproducing the results** (times measured on an Apple M3 Pro with 3 threads):

| Result | Command | Writes | Time |
|---|---|---|---|
| 46 / 46 closed-form checks, truss, beam and patch-test errors | `make validation` | `results/validation.json` | about 1 s |
| Convergence rates (cantilever, Lamé, Kirsch), locking and clamping studies, convergence figures | `make convergence` | `results/convergence_*.json`, `results/locking.json`, `results/cantilever_full_clamp.json`, `docs/images/convergence_*.png` | about 100 s |
| Cross-check against DOLFINx (needs Docker and the `dolfinx/dolfinx:v0.10.0` image) | `make dolfinx` | `results/dolfinx_crosscheck.json` | under a minute |
| Q9 and QM6: trapezoidal-mesh convergence and locking | `make elements` | `results/distorted_mesh.json`, `results/locking_qm6_q9.json`, `docs/images/distorted_mesh.png` | a few minutes |
| SPR stress recovery and ZZ error estimator: effectivity indices, wall stresses | `make estimator` | `results/error_estimator.json`, `docs/images/error_estimator.png` | a few minutes |
| Stress concentration factor of the plate with a hole, stress figure | `make plate` | `results/plate_with_hole.json`, `docs/images/plate_hole_stress.png` | about 35 s |
| Truss and frame examples, deformed-shape figure | `make structures` | `results/structures.json`, `docs/images/deformed_shapes.png` | about 1 s |
| Everything above plus the test suite | `make all` | all of the above | the sum of the rows above |

```python
import numpy as np
import femsolver as fs
from femsolver.mesh import plate_with_hole

mesh = plate_with_hole(radius=1.0, half_width=20.0, n_arc=24, n_radial=40, element="Q8")
model = fs.Solid2D(mesh, fs.plane_stress(E=70e3, nu=0.33))
f = model.traction_load(mesh.edges_where(lambda x: np.isclose(x[:, 0], 20.0)), (1.0, 0.0))
bc = fs.Dirichlet()
bc.add(model.dofs(mesh.nodes_where(lambda x: np.isclose(x[:, 0], 0.0)), "x"))
bc.add(model.dofs(mesh.nodes_where(lambda x: np.isclose(x[:, 1], 0.0)), "y"))
sol = model.solve(f, bc)
stress = sol.nodal_stress()  # (n_nodes, 3): sxx, syy, sxy
vm = sol.von_mises_nodal()
```

## Repository layout

```text
femsolver/
  elements/shapes.py   T3, T6, Q4, QM6, Q8, Q9 reference elements, edges, stress extrapolation
  elements/truss.py    2D/3D bars
  elements/frame.py    2D Euler-Bernoulli frames, member loads, N/V/M diagrams
  solid2d.py           plane elasticity: stiffness, loads, stresses, error norms
  solver.py            sparse assembly, Dirichlet partitioning, reactions
  mesh.py              Mesh class, mapped/structured generators, merging
  quadrature.py        Gauss rules (line, square, triangle)
  materials.py         plane stress / plane strain, von Mises
  analytical.py        Timoshenko-Goodier, Kirsch, Lamé, Heywood fit
  problems.py          set-ups shared by tests, examples and the study
  benchmarks.py        verification cases with tolerances
  convergence.py       convergence, locking and clamping studies, rate fitting
  recovery.py          superconvergent patch recovery, Zienkiewicz-Zhu error estimator
  gmsh_io.py           reader for 2D Gmsh .msh files
  plotting.py          mesh / contour helpers (matplotlib)
examples/              scripts behind every JSON file and figure
tests/                 pytest suite (run in CI); tests/meshes/ Gmsh test meshes
results/               raw outputs (JSON, Markdown table)
docs/images/           figures
docs/results.md        result tables, figures and discussion behind the README
docs/verification.md   full verification table and set-ups, other tests, DOLFINx cross-check
docs/elements.md       Q9, QM6 and the distorted-mesh study
docs/recovery.md       patch recovery and the error estimator
```

## Limitations

- Linear, static, small strain, isotropic material only. No dynamics, buckling, plasticity, contact or geometric nonlinearity.
- 2D continuum only (plus 3D trusses); no 3D solid elements, no shells.
- Full integration only. T3 and Q4 lock in bending with elongated elements and in plane strain near nu = 0.5; Q8 and Q9 also lock volumetrically, from a small error, and QM6, the only element whose plane-strain error stays flat near nu = 0.5, is the stiffest of the quadratic and enhanced elements in bending (numbers in [docs/results.md](docs/results.md#locking)). Plane strain is verified at nu = 0.3 only. No B-bar, reduced-integration or mixed elements.
- Q8 (serendipity) drops to order 1 on meshes of trapezoids ([docs/elements.md](docs/elements.md)); only that one kind of distortion is tested.
- Euler-Bernoulli frames: no shear deformation, no member releases (hinges), no second-order effects.
- One element type per mesh. The only mesher is the structured mapped one; unstructured meshes have to come from Gmsh files.
- Direct sparse solve only (SuperLU with its default ordering). The largest runs here (185,730 to 264,450 dofs) take 16 to 22 s each; much larger models would need a sparse Cholesky factorisation or an iterative solver.
- `Solution.nodal_stress` is Gauss-point extrapolation plus averaging; SPR and the ZZ error estimator are separate (`femsolver/recovery.py`) and drive no adaptive refinement.
- The T6 L2 rate at the finest cantilever mesh was not separated from round-off in the solve ([docs/results.md](docs/results.md#convergence)).

## Data sources and licences

No external data is used; every reference value comes from a closed-form solution implemented in `femsolver/analytical.py` or `femsolver/benchmarks.py`.

- S. P. Timoshenko, J. N. Goodier. *Theory of Elasticity*, 3rd ed. McGraw-Hill, 1970.
- C. E. Augarde, A. J. Deeks. The use of Timoshenko's exact solution for a cantilever beam in adaptive analysis. *Finite Elements in Analysis and Design* 44 (2008) 595-601.
- G. Kirsch. Die Theorie der Elastizität und die Bedürfnisse der Festigkeitslehre. *Zeitschrift des Vereines deutscher Ingenieure* 42 (1898) 797-807.
- G. Lamé. *Leçons sur la théorie mathématique de l'élasticité des corps solides.* Paris, 1852.
- J. R. Barber. *Elasticity*, 3rd ed. Springer, 2010 (Kirsch displacement field).
- R. H. MacNeal, R. L. Harder. A proposed standard set of problems to test finite element accuracy. *Finite Elements in Analysis and Design* 1 (1985) 3-20.
- R. B. Heywood. *Designing by Photoelasticity.* Chapman and Hall, 1952.
- D. A. Dunavant. High degree efficient symmetrical Gaussian quadrature rules for the triangle. *Int. J. Numer. Meth. Eng.* 21 (1985) 1129-1148.
- G. Strang, G. J. Fix. *An Analysis of the Finite Element Method.* Prentice-Hall, 1973 (a priori estimates).
- R. L. Taylor, J. C. Simo, O. C. Zienkiewicz, A. C. Chan. The patch test: a condition for assessing FEM convergence. *Int. J. Numer. Meth. Eng.* 22 (1986) 39-62.
- D. N. Arnold, D. Boffi, R. S. Falk. Approximation by quadrilateral finite elements. *Mathematics of Computation* 71 (2002) 909-922.
- E. L. Wilson, R. L. Taylor, W. P. Doherty, J. Ghaboussi. Incompatible displacement models. In *Numerical and Computer Methods in Structural Mechanics*, Academic Press, 1973, 43-57.
- R. L. Taylor, P. J. Beresford, E. L. Wilson. A non-conforming element for stress analysis. *Int. J. Numer. Meth. Eng.* 10 (1976) 1211-1219.
- O. C. Zienkiewicz, J. Z. Zhu. The superconvergent patch recovery and a posteriori error estimates. Part 1: The recovery technique. *Int. J. Numer. Meth. Eng.* 33 (1992) 1331-1364.

## Licence

MIT, see [LICENSE](LICENSE).
