# fem-solver-python

[![CI](https://github.com/david-jeczmionek/fem-solver-python/actions/workflows/ci.yml/badge.svg)](https://github.com/david-jeczmionek/fem-solver-python/actions/workflows/ci.yml)

A linear-static finite element (FE) solver written from scratch in numpy and scipy.sparse. It covers 2D and 3D pin-jointed trusses, 2D Euler-Bernoulli frames, and plane stress and plane strain elasticity with 3-node and 6-node triangles (T3, T6) and 4-node and 8-node quadrilaterals (Q4, Q8). All 46 closed-form checks are inside their tolerances, and a mesh-convergence study recovers the theoretical energy-norm orders (1 for T3/Q4, 2 for T6/Q8) on the cantilever and the Lamé cylinder; on the plate with a hole the step rates at the finest mesh are 0.98 to 0.99 and 1.96. `make all` reruns the tests, the verification table, the convergence study and all figures (run times under [Quick start](#quick-start)).

| Result | Value | Source |
|---|---|---|
| Closed-form checks inside tolerance | 46 / 46 (43 against the exact solution of the modelled problem, 3 against a related idealisation) | `results/validation.json` |
| Trusses, beams, patch tests (displacements and edge tractions) | error <= 3.5e-13 (relative for beams; scaled by the applied load for truss member forces and patch tests) | `results/validation.json` |
| Energy-norm rate, cantilever, T3 / Q4 / T6 / Q8 (theory 1 / 1 / 2 / 2) | 0.995 / 0.999 / 1.993 / 2.000 | `results/convergence_cantilever.json` |
| L2 (root-mean-square) displacement rate, cantilever, same order (theory 2 / 2 / 3 / 3) | 1.991 / 1.999 / 3.234 / 3.028 (T6: 3.03 at the finest step, see below) | `results/convergence_cantilever.json` |
| Same discrete problems solved by DOLFINx 0.10 (11 cases: T3, Q4, T6, Q9, and Q8 as serendipity S2, on rectangles, trapezoids and curved cells) | relative difference <= 2.9e-11 | `results/dolfinx_crosscheck.json` |
| Stress concentration factor Kt = sxx(0, a) / s0 of a square plate with a hole, W/a = 40 (plate half-width over hole radius), Q8 48 x 80 mesh (Kirsch: 3) | 3.006 | `results/plate_with_hole.json` |

![Mesh convergence on the cantilever](docs/images/convergence_cantilever.png)

*Relative energy-norm (left) and L2 displacement (right) error against element size h / D (D = beam depth) for the plane-stress cantilever; rates fitted on the three finest meshes.*

## What the numbers say

- **Trusses and frames are exact to round-off.** The Hermite cubics are the homogeneous solutions of EI v'''' = 0, so with consistent load vectors the nodal displacements and member end forces of an Euler-Bernoulli beam are exact for any number of elements. The largest observed error is 3.5e-13 (inclined cantilever; tolerances in [Verification](#verification)). A fixed-base portal frame matches a slope-deflection solution to 4.8e-8, the limit set by making its members axially rigid.
- **The patch tests pass for all four continuum elements** on the MacNeal-Harder distorted patch, with prescribed displacements and with consistent edge tractions (errors at the 1e-14 level). The patch test confirms consistency: a constant stress state is reproduced. The convergence orders come from the convergence study, not from the patch test.
- **Convergence orders match the a priori estimates on these meshes.** The cantilever (rectangular domain, cubic solution), the annulus and the plate with a hole are smooth maps of structured grids. Rates fitted on the three finest meshes:

  | Problem | Energy-norm rate, T3 / Q4 / T6 / Q8 | L2 rate, T3 / Q4 / T6 / Q8 |
  |---|---|---|
  | Theory | 1 / 1 / 2 / 2 | 2 / 2 / 3 / 3 |
  | Cantilever (plane stress) | 1.00 / 1.00 / 1.99 / 2.00 | 1.99 / 2.00 / 3.23 / 3.03 |
  | Lamé cylinder (plane strain) | 1.00 / 1.00 / 1.99 / 2.00 | 2.00 / 2.00 / 3.03 / 3.00 |
  | Plate with a hole, Kirsch tractions | 0.97 / 0.98 / 1.93 / 1.94 | 1.92 / 1.94 / 3.13 / 2.99 |
  | Lamé cylinder, T6 / Q8 with mid-side nodes on the chords | - / - / 1.99 / 2.00 | - / - / 2.00 / 2.00 |
  | Plate with a hole, T6 / Q8 with mid-side nodes on the chords | - / - / 1.94 / 1.94 | - / - / 2.14 / 2.07 |

  At the same 66,690 degrees of freedom (dofs) the cantilever's T6 energy error is 6.9e-5 against 2.9e-2 for T3, a factor of about 400. The values are in `results/convergence_cantilever.json`, `results/convergence_lame.json` and `results/convergence_kirsch.json`; h is the same cell-side definition in every study.
- **The plate rates are still approaching theory.** The step rates at its finest pair of meshes (n = 32 to 64) are 0.98 (T3), 0.99 (Q4), 1.96 (T6) and 1.96 (Q8).
- **T6 L2 on the cantilever looks faster than theory, but it is a transient.** The step rates for ny = 4 to 8, 8 to 16, 16 to 32 and 32 to 64 are 3.67, 3.61, 3.44 and 3.03. The exact displacement is cubic, so the asymptotic order cannot exceed 3. The finest relative L2 error is 9.3e-10, and round-off in the direct solve was not separated from discretisation error at that level.
- **On curved boundaries the L2 order needs the mid-side nodes on the arcs.** With them on the chords instead (last two rows of the table), T6 and Q8 keep the energy rate, but their L2 rate falls to about 2 and the finest cylinder energy error grows: T6 7.1e-5 against 3.6e-5, Q8 5.0e-5 against 3.2e-5.

![Convergence on curved domains](docs/images/convergence_curved.png)

*Left and middle: energy-norm error on the plate with a hole and the Lamé cylinder. Right: L2 error on the cylinder, curved against straight-sided T6/Q8 edges.*

- **Locking.** Q4 and T3 converge at the optimal rates on the square-cell cantilever: Q4 on 64 x 8 is 0.75% off the Timoshenko-Goodier tip deflection and T3 on 128 x 16 is 1.3% off, which is ordinary discretisation error. They are over-stiff in bending, though, and lock with elongated elements. Plane strain locks volumetrically as nu approaches 0.5. QM6, Q4 with incompatible modes, removes both. From `results/locking.json` and, for QM6 and Q9, `results/locking_qm6_q9.json`:

  | Element | Tip deflection / exact, 2 elements through the depth, element aspect ratio 1 / 2 / 4 / 8 | Relative error of u_r(a), Lamé cylinder 16 x 32, nu = 0.3 / 0.49 / 0.499 / 0.4999 |
  |---|---|---|
  | T3 | 0.544 / 0.376 / 0.172 / 0.059 | 8.1e-3 / 8.8e-2 / 0.37 / 0.63 |
  | Q4 | 0.893 / 0.712 / 0.394 / 0.143 | 8.3e-4 / 1.0e-2 / 9.2e-2 / 0.50 |
  | QM6 | 0.999 / 0.996 / 0.985 / 0.938 | 5.3e-4 / 7.9e-4 / 8.1e-4 / 8.1e-4 |
  | T6 | 1.000 / 0.999 / 0.994 / 0.956 | 1.7e-5 / 9.5e-5 / 2.5e-4 / 4.1e-4 |
  | Q8 | 1.000 / 1.000 / 0.997 / 0.968 | 1.6e-7 / 4.1e-6 / 4.1e-5 / 4.1e-4 |
  | Q9 | 1.000 / 1.000 / 0.997 / 0.969 | 2.8e-7 / 4.2e-6 / 4.2e-5 / 4.1e-4 |

- **On distorted meshes Q8 loses an order; Q9 and T6 do not.** On a cantilever mesh of trapezoids that stay trapezoids under refinement, serendipity Q8 falls to energy rate 0.97 against 1.96 for Q9, as Arnold, Boffi and Falk (2002) predict; T6 and the linear elements keep their orders. DOLFINx's serendipity element gives the same Q8 solution on these trapezoids (to 2.3e-11), so the loss belongs to the element space, not to this code. Set-up, table and figure in [`docs/elements.md`](docs/elements.md).

- **Finite plates are not Kirsch plates.** Kt = sxx(0, a) / s0 on the 48 x 80 Q8 mesh (48 x 80 elements per block, 7,680 cells, 46,786 dofs), from `results/plate_with_hole.json`:

  | W/a | 5 | 10 | 20 | 40 |
  |---|---|---|---|---|
  | Square plate | 3.360 | 3.086 | 3.022 | 3.006 |
  | Strip three times as long as it is wide | 3.153 | 3.036 | 3.009 | not run |
  | Heywood's long-strip fit | 3.140 | 3.032 | 3.008 | 3.002 |

  The mesh is not the cause of the excess over 3: at W/a = 20, refining from 3,058 to 185,730 dofs moves Kt from 3.0240 to 3.0213, and the 48 x 80 value is 1.6e-4 above the finest one. The square plate stays above Heywood's fit because its loaded edges are close to the hole; the long strip is 0.4% above the fit at W/a = 5 and closer at 10 and 20. With Kirsch tractions applied on the boundary instead, Q8 gives Kt = 3.0022 at n = 32.

![Plate with a hole](docs/images/plate_hole_stress.png)

*Left: sxx near the hole at W/a = 20. Middle: sxx along x = 0 against Kirsch. Right: Kt against W/a for the square plate and the long strip, with Heywood's fit.*

- **Nodal stresses at boundaries are the weakest output.** At the inner wall of the cylinder the Q8 16 x 32 hoop stress is off by 0.1% and the radial stress by 0.4%, while the displacements are within 2e-7. These are Gauss-point stresses extrapolated and averaged; superconvergent patch recovery (SPR) cuts the two errors to 4.9e-4 and 7.9e-4. The Zienkiewicz-Zhu error estimate built on it is within 2.6% of the true energy-norm error on the finest meshes of all three test problems, for all six elements ([`docs/recovery.md`](docs/recovery.md)).

## Method

- **Elements.** Bars (2D/3D) with `EA/L [c c^T, -c c^T; -c c^T, c c^T]`; frame members with axial and Hermite bending stiffness, rotated to global axes; isoparametric T3, Q4, T6, serendipity Q8 and Lagrange Q9, and QM6 (Q4 plus incompatible modes condensed per element, [`docs/elements.md`](docs/elements.md)) for 2D elasticity with the constitutive matrix `D` for plane stress or plane strain (`femsolver/materials.py`).
- **Quadrature.** Gauss-Legendre on lines and squares; triangle rules of degree 1, 2 and 5 (Dunavant) and collapsed Gauss rules above that. Stiffness uses 1 / 3 / 2x2 / 3x3 points for T3 / T6 / Q4 and QM6 / Q8 and Q9 (full integration, no spurious modes, checked by an eigenvalue test). Error norms use rules several orders higher.
- **Loads.** Consistent nodal loads `f = int N^T t dS` for edge tractions (constant, callable `t(x, n)`, pressure, or an exact stress field `sigma n`) and `f = int N^T b dA` for body forces; member distributed (linear) and concentrated loads for frames.
- **Assembly and solve.** All element matrices of a mesh are built in one `einsum` per quadrature rule and scattered as COO triplets. Dirichlet conditions are applied by partitioning, `K_ff u_f = f_f - K_fc u_c`, solved with SuperLU; reactions are `K u - f` on the constrained dofs. A singular `K_ff` (mechanism or unrestrained rigid-body mode) raises `SingularStiffnessError`. Three checks catch it: an exactly singular factorisation, a large solve residual, and a probe that solves for a fixed random vector, which finds rigid-body modes that the load does not excite.
- **Post-processing.** Stresses at Gauss points, extrapolated to nodes with a polynomial fitted through the Gauss values and averaged over elements; von Mises with `sigma_zz = nu (sigma_xx + sigma_yy)` in plane strain; frame diagrams of axial force N, shear V and bending moment M including member loads; energy-norm error from the exact stress field and L2 error from the exact displacement field. The deflected shape of a frame member is the Hermite interpolation of its end displacements: exact along an unloaded member, but exact only at the end nodes of a member that carries a load, because the particular solution of the member load is not added.
- **Meshes.** Structured grids on [0, 1]^2 pushed through a mapping: rectangle, annulus sector, and a two-block quarter plate with a hole; and a rectangle of trapezoids for the distorted-mesh study. Unstructured 2D meshes are read from Gmsh `.msh` files (ASCII formats 2.2 and 4.1, `femsolver/gmsh_io.py`), with physical curves returned as boundary edges oriented for traction loads; the test meshes in `tests/meshes/` were written by Gmsh 4.14 (`make gmsh-meshes`). Quadratic mid-side nodes come from the same mapping, so they sit on the arcs. The hole mesh is graded so the first ring of elements is roughly square. A mesh size h is the side of the square cell with the mean cell area, with two triangles per cell.

## Verification

`tests/test_validation.py` asserts every check. The full table with the finite element value, the reference, the error and the tolerance of each of the 46 rows is in [`results/validation_table.md`](results/validation_table.md); set-ups and the other tests are in [`docs/verification.md`](docs/verification.md). The tolerances on the continuum rows are regression guards set at about 2 to 3 times the discretisation error of the stated mesh. The convergence rates above are the accuracy evidence. The rows marked "reference" compare with a related problem, so their tolerance covers the known difference.

| Case | Quantity | Mesh | Worst error | Tolerance |
|---|---|---|---:|---:|
| Pratt truss, tripod (3D) | member forces (scaled), reaction | 13 and 3 bars | 1.8e-15 | 1e-9, 1e-12 |
| Three-bar truss, unequal areas | bar forces (depend on the area ratio) | 3 bars | 1.3e-16 | 1e-10 |
| Cantilever, supported and fixed beams, inclined cantilever | deflections, slopes, moments | 1 to 4 beam elements | 3.5e-13 | 1e-10 |
| Portal frame vs slope-deflection | sway, base moments | 3 beam elements, A x 1e6 | 4.8e-8 | 1.5e-7 |
| Patch tests T3 / Q4 / T6 / Q8, displacements and edge tractions | stress, displacement | 5 or 10 cells | 3.3e-14 | 1e-10 |
| Cantilever vs Timoshenko-Goodier | tip deflection Q8 / T6 / Q4 / T3 | 32 x 4, 32 x 4, 64 x 8, 128 x 16 | 1.5e-6 / 1.0e-5 / 7.5e-3 / 1.3e-2 | 3e-5 / 3e-5 / 1.5e-2 / 2e-2 |
| Cantilever, fully clamped root (reference: Timoshenko-Goodier support) | Q8 tip deflection | Q8 32 x 4 | 1.5e-3 | 3e-3 |
| Plate with hole, W/a = 20 (reference: infinite plate) | Kt, syy(a, 0) / s0 | Q8 24 x 40 per block | 7.4e-3, 1.7e-2 | 2e-2, 3e-2 |
| Plate with hole, Kirsch tractions | Kt | Q8 16 x 16 per block | 2.4e-3 | 5e-3 |
| Lamé cylinder, plane strain | u_r at r = a and r = b | Q8 16 x 32 | 1.6e-7, 1.9e-7 | 1e-6 |
| Lamé cylinder, plane strain | hoop and radial stress at r = a | Q8 16 x 32 | 1.0e-3, 4.1e-3 | 3e-3, 1e-2 |

Notes:

- The cantilever uses L = 8, D = 1, P = 1, E = 1000, nu = 0.3 (consistent units) and the Timoshenko-Goodier displacements prescribed on x = 0. The reference tip deflection 2.0700 is PL^3/(3EI) = 2.048 plus the shear term 0.022. With every root node fixed instead, the tip is 0.15% below it on the 32 x 4 mesh and 0.081% below on 512 x 64, still falling slowly because of the singular stresses at the clamped corners; the effect of the support itself is at most about 0.08%, not extrapolated.
- The W/a = 20 plate row uses a coarser mesh than the 48 x 80 sweep: its Kt is 7.4e-4 above the mesh-converged FE value (3.02135 on 96 x 160 per block) and its syy is 5.3e-4 below the mesh-converged one, so most of the 7.4e-3 deviation from 3 is the finite plate, not the mesh.
- The cylinder uses a = 1, b = 2, p = 1, E = 1000, nu = 0.3.

![Deformed shapes](docs/images/deformed_shapes.png)

*The Pratt truss of the table with its member forces, a fixed-base portal frame under an eave load and a roof UDL (uniformly distributed load), and the Q8 32 x 4 cantilever coloured by von Mises stress.*

## Quick start

Needs Python 3.11 or newer (`python3 --version`; many systems still ship an older `python3`), about
200 MB of disk for the virtual environment, no GPU, no credentials and no downloads besides the pip
packages. Tested on macOS (Apple M3 Pro) and in CI on Ubuntu.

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
docs/verification.md   full verification set-ups and the list of other tests
```

## Limitations

- Linear, static, small strain, isotropic material only. No dynamics, buckling, plasticity, contact or geometric nonlinearity.
- 2D continuum only (plus 3D trusses); no 3D solid elements, no shells.
- Full integration only. Q4 and T3 are over-stiff in bending and lock with elongated elements, and T3, Q4 and T6 lock volumetrically in plane strain near nu = 0.5 (numbers above); QM6 is the one locking-free element. Plane strain is verified at nu = 0.3 only. No B-bar, reduced-integration or mixed elements.
- Q8 (serendipity) drops to order 1 on meshes of trapezoids (above); only that one kind of distortion is tested.
- Euler-Bernoulli frames: no shear deformation, no member releases (hinges), no second-order effects.
- One element type per mesh. The only mesher is the structured mapped one; unstructured meshes have to come from Gmsh files.
- Direct sparse solve only (SuperLU with its default ordering). The largest runs here (185,730 to 264,450 dofs) take 16 to 22 s each; much larger models would need a sparse Cholesky factorisation or an iterative solver.
- `Solution.nodal_stress` is Gauss-point extrapolation plus averaging; SPR and the ZZ error estimator are separate (`femsolver/recovery.py`) and drive no adaptive refinement.
- The T6 L2 rate at the finest cantilever mesh was not separated from round-off in the solve (see above).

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
