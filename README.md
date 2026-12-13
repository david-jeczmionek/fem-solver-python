# fem-solver-python

A small linear-static finite element solver written from scratch in numpy and
scipy.sparse: 2D and 3D pin-jointed trusses, 2D Euler-Bernoulli frames, and 2D
linear elasticity (plane stress and plane strain) with T3, Q4, T6 and Q8
elements. Every element family is checked against closed-form solutions with a
stated tolerance (37 checks, all inside tolerance; 34 compare with the exact
solution of the modelled problem, 3 with a related idealisation). A
mesh-convergence study recovers the theoretical energy-norm orders on the
cantilever and the Lame cylinder (1 for T3/Q4, 2 for T6/Q8); on the plate with
a hole the rates are 0.96 and 1.9, still pre-asymptotic at the finest mesh.
`make all` reruns the tests, the validation table, the convergence study and
all figures in about 100 s (Apple M3 Pro, 3 threads).

| Result | Value | Source |
|---|---|---|
| Analytical checks inside their tolerance | 37 / 37 (34 against the exact solution of the modelled problem, 3 against a related idealisation) | `results/validation.json` |
| Trusses and frames (method of joints, PL^3/3EI, 5wL^4/384EI, wL^2/12, Pab^2/L^2) | error <= 3.5e-13 (relative for beams and frames, scaled by the applied load for truss member forces) | `results/validation.json` |
| Patch test, MacNeal-Harder distorted patch (5 quads, or 10 triangles from splitting them), T3 / Q4 / T6 / Q8 | max stress error <= 6.6e-15 | `results/validation.json` |
| Energy-norm rate, cantilever, T3 / Q4 / T6 / Q8 (theory 1 / 1 / 2 / 2) | 0.995 / 0.999 / 1.986 / 2.000 | `results/convergence_cantilever.json` |
| L2 displacement rate, cantilever, T3 / Q4 / T6 / Q8 (theory 2 / 2 / 3 / 3) | 1.991 / 1.999 / 3.521 / 3.028 | `results/convergence_cantilever.json` |
| Kt of a plate with a hole, W/a = 40, Q8 48 x 80 (Kirsch: 3) | 3.006 | `results/plate_with_hole.json` |
| Thick cylinder, plane strain, Q8 16x32: u_r(a) / hoop stress at a vs Lame | error 1.6e-7 / 1.0e-3 | `results/validation.json` |

## Figures

![Mesh convergence on the cantilever](docs/images/convergence_cantilever.png)

*Relative energy-norm (left) and L2 displacement (right) error against element
size for the plane-stress cantilever with the exact displacements prescribed on
x = 0; rates fitted on the three finest meshes. `examples/convergence_study.py`.*

![Convergence on curved domains](docs/images/convergence_curved.png)

*Relative energy-norm error on the plate with a hole loaded by Kirsch tractions
(left) and on the plane-strain Lame cylinder (right).
`examples/convergence_study.py`.*

![Plate with a hole](docs/images/plate_hole_stress.png)

*Square plate with a hole in uniaxial tension, Q8 48 x 80 mesh: sxx near the
hole at W/a = 20 (left), sxx along x = 0 for W/a = 20 and 5 against Kirsch
(middle), Kt against W/a with Heywood's long-strip fit (right).
`examples/plate_with_hole.py`.*

![Deformed shapes](docs/images/deformed_shapes.png)

*Deformed shapes, displacements scaled: the Pratt truss of the validation table
with its member forces, a fixed-base portal frame under an eave load and a roof
UDL, and the Q8 32 x 4 cantilever coloured by von Mises stress. The portal
frame is illustrative: its numbers in `results/structures.json` are not
compared with an independent solution. `examples/structures.py`.*

## What the numbers say

- **Trusses and frames are exact to round-off.** The Hermite cubics are the
  homogeneous solutions of EI v'''' = 0, so with consistent load vectors the
  nodal displacements and member end forces of an Euler-Bernoulli beam are
  exact for any number of elements. The tests use tolerances of 1e-9 (member
  forces, scaled by the applied load) and 1e-12 (reaction) for the trusses and
  1e-10 (relative) for the beams; the largest observed error is 3.5e-13
  (inclined cantilever).
- **All four continuum elements pass the patch test** on the MacNeal-Harder
  distorted patch (errors at 1e-15 level), which together with the observed
  rates is the practical evidence that the formulation converges.
- **Convergence orders match the a priori estimates.** On the cantilever
  (rectangular domain, smooth cubic solution) the fitted energy-norm rates are
  1.00 for T3/Q4 and 1.99/2.00 for T6/Q8, the L2 rates 1.99/2.00 for T3/Q4 and
  3.03 for Q8. At the same 66,690 dofs the T6 energy error is 6.9e-5 against
  2.9e-2 for T3, a factor of about 400.
- **T6 is faster than theory in L2 over the tested range** (fitted 3.52). The
  step-by-step rate peaks at 3.67 and has dropped to 3.44 at the finest pair of
  meshes, so this looks pre-asymptotic on this structured mesh rather than a
  higher order; it was not investigated further.
- **Curved boundaries keep the order with isoparametric quadratics.** On the
  Lame cylinder the energy rates are 2.01 (T6) and 1.99 (Q8). On the
  plate-with-hole benchmark they are 1.92 and 1.89 and the linear elements
  reach 0.96: the stress gradient at the hole keeps these meshes in the
  pre-asymptotic range up to the finest mesh tested (n = 32).
- **Low-order elements are poor in bending.** On a 128 x 16 mesh T3 is still
  1.3 % off the cantilever tip deflection, and Q4 on 64 x 8 is 0.75 % off; Q8
  is within 1.5e-6 on 32 x 4. No locking-free variants (incompatible modes,
  selective integration) are implemented.
- **Finite plates are not Kirsch plates.** For a square plate on a 48 x 80 Q8
  mesh (46,786 dofs) Kt is 3.360, 3.086, 3.022 and 3.006 for W/a = 5, 10, 20,
  40. The mesh is not the cause of the excess over 3: at W/a = 20 refining from
  3,058 to 185,730 dofs moves Kt from 3.0240 to 3.0213, and the 48 x 80 value
  is 1.6e-4 above the finest one. The square plate stays above Heywood's
  long-strip fit (3.140, 3.032, 3.008, 3.002) because its loaded edges are
  close to the hole.
  With Kirsch tractions applied on the boundary instead, Q8 gives Kt = 3.0022
  at n = 32.
- **Nodal stresses at boundaries are the weakest output.** At the inner wall of
  the cylinder the Q8 16x32 hoop stress is off by 0.1 % and the radial stress by
  0.4 %, while the displacements are within 2e-7. Stresses are extrapolated
  from Gauss points and averaged, with no superconvergent patch recovery.

## Method

- **Elements.** Bars (2D/3D) with `EA/L [c c^T, -c c^T; -c c^T, c c^T]`;
  frame members with axial + Hermite bending stiffness, rotated to global
  axes; isoparametric T3, Q4, T6 and serendipity Q8 for 2D elasticity with
  `D` for plane stress or plane strain (`femsolver/materials.py`).
- **Quadrature.** Gauss-Legendre on lines and squares; triangle rules of
  degree 1, 2 and 5 (Dunavant) and collapsed Gauss rules above that. Stiffness
  uses 1 / 3 / 2x2 / 3x3 points for T3 / T6 / Q4 / Q8 (full integration, no
  spurious modes, checked by an eigenvalue test). Error norms use rules
  several orders higher.
- **Loads.** Consistent nodal loads `f = int N^T t dS` for edge tractions
  (constant, callable `t(x, n)`, pressure, or an exact stress field `sigma n`)
  and `f = int N^T b dA` for body forces; member distributed (linear) and
  concentrated loads for frames.
- **Assembly and solve.** All element matrices of a mesh are built in one
  `einsum` per quadrature rule and scattered as COO triplets. Dirichlet
  conditions are applied by partitioning, `K_ff u_f = f_f - K_fc u_c`, solved
  with SuperLU; reactions are `K u - f` on the constrained dofs. A singular or
  near-singular `K_ff` (mechanism) raises `SingularStiffnessError`.
- **Post-processing.** Stresses at Gauss points, extrapolated to nodes with a
  polynomial fitted through the Gauss values and averaged over elements; von
  Mises with `sigma_zz = nu (sigma_xx + sigma_yy)` in plane strain; frame
  N/V/M diagrams including member loads; energy-norm error from the exact
  stress field and L2 error from the exact displacement field.
- **Meshes.** Structured grids on [0, 1]^2 pushed through a mapping: rectangle,
  annulus sector, and a two-block quarter plate with a hole. Quadratic
  mid-side nodes come from the same mapping, so they sit on the arcs. The hole
  mesh is graded so the first ring of elements is roughly square.

## Validation

`tests/test_validation.py` asserts every row below
(`results/validation_table.md`, regenerated by `make validation`). "Scaled"
errors are divided by a stated scale (the applied load for truss forces, 1 for
the patch test) instead of by the reference value. The patch-test rows store
the normalised error itself, so their FE and Reference cells are empty. Rows
marked "(reference: ...)" compare with the solution of a related problem (the
Timoshenko-Goodier support, an infinite plate), not of the modelled one; their
tolerance is set to cover the known difference (see the notes below).

| Case | Quantity | Mesh | FE | Reference | Error | Tolerance |
|---|---|---|---:|---:|---:|---:|
| Pratt truss (2D, determinate) | member forces, worst member #2 [N] | 13 bars | 11250 | 11250 | 1.8e-15 (scaled) | 1e-09 |
| Pratt truss (2D, determinate) | vertical reaction at L0 [N] | 13 bars | 15000 | 15000 | 8.5e-16 | 1e-12 |
| Tripod (3D, determinate) | member forces, worst member #0 [N] | 3 bars | -1.49292 | -1.49292 | 1.4e-16 (scaled) | 1e-09 |
| Cantilever, tip load | tip deflection [m] | 4 beam elements | 0.0267857 | 0.0267857 | 3.7e-14 | 1e-10 |
| Cantilever, tip load | tip slope [rad] | 4 beam elements | 0.0133929 | 0.0133929 | 3.5e-14 | 1e-10 |
| Cantilever, tip load | root moment [N m] | 4 beam elements | 15000 | 15000 | 4.4e-14 | 1e-10 |
| Simply supported, UDL | midspan deflection [m] | 4 beam elements | 0.0401786 | 0.0401786 | 2.6e-15 | 1e-10 |
| Simply supported, UDL | midspan moment [N m] | 4 beam elements | 18000 | 18000 | 4.0e-15 | 1e-10 |
| Simply supported, UDL | end slope [rad] | 4 beam elements | 0.0214286 | 0.0214286 | 2.6e-15 | 1e-10 |
| Fixed-fixed, UDL | end moment [N m] | 4 beam elements | 6250 | 6250 | 5.8e-16 | 1e-10 |
| Fixed-fixed, UDL | midspan moment [N m] | 4 beam elements | 3125 | 3125 | 1.2e-15 | 1e-10 |
| Fixed-fixed, UDL | midspan deflection [m] | 4 beam elements | 0.00290644 | 0.00290644 | 3.0e-16 | 1e-10 |
| Fixed-fixed, point load at a = 0.3L | moment at A [N m] | 1 beam element | 5880 | 5880 | 0.0e+00 | 1e-10 |
| Fixed-fixed, point load at a = 0.3L | moment at B [N m] | 1 beam element | 2520 | 2520 | 0.0e+00 | 1e-10 |
| Propped cantilever, UDL | prop reaction [N] | 2 beam elements | 3000 | 3000 | 0.0e+00 | 1e-10 |
| Propped cantilever, UDL | fixed-end moment [N m] | 2 beam elements | 4000 | 4000 | 0.0e+00 | 1e-10 |
| Cantilever inclined at 30 deg | deflection normal to axis [m] | 3 beam elements | 0.0267857 | 0.0267857 | 3.5e-13 | 1e-10 |
| Patch test T3 | max stress error / max stress [-] | 10 cells | - | - | 1.6e-15 (scaled) | 1e-10 |
| Patch test T3 | max nodal displacement error / max u [-] | 10 cells | - | - | 3.2e-16 (scaled) | 1e-10 |
| Patch test Q4 | max stress error / max stress [-] | 5 cells | - | - | 1.2e-15 (scaled) | 1e-10 |
| Patch test Q4 | max nodal displacement error / max u [-] | 5 cells | - | - | 1.6e-16 (scaled) | 1e-10 |
| Patch test T6 | max stress error / max stress [-] | 10 cells | - | - | 6.6e-15 (scaled) | 1e-10 |
| Patch test T6 | max nodal displacement error / max u [-] | 10 cells | - | - | 4.8e-16 (scaled) | 1e-10 |
| Patch test Q8 | max stress error / max stress [-] | 5 cells | - | - | 6.6e-15 (scaled) | 1e-10 |
| Patch test Q8 | max nodal displacement error / max u [-] | 5 cells | - | - | 5.6e-16 (scaled) | 1e-10 |
| Plane-stress cantilever vs Timoshenko-Goodier | Q8 tip deflection [-] | Q8 32x4 | 2.07 | 2.07 | 1.5e-06 | 1e-04 |
| Plane-stress cantilever vs Timoshenko-Goodier | T6 tip deflection [-] | T6 32x4 | 2.06998 | 2.07 | 1.0e-05 | 1e-04 |
| Plane-stress cantilever vs Timoshenko-Goodier | Q4 tip deflection [-] | Q4 64x8 | 2.05458 | 2.07 | 7.5e-03 | 1.5e-02 |
| Plane-stress cantilever vs Timoshenko-Goodier | T3 tip deflection [-] | T3 128x16 | 2.04277 | 2.07 | 1.3e-02 | 2e-02 |
| Plane-stress cantilever, fully clamped root (reference: T-G support) | Q8 tip deflection [-] | Q8 32x4 | 2.06692 | 2.07 | 1.5e-03 | 2e-02 |
| Plate with hole, W/a = 20, uniform tension (reference: infinite plate) | Kt = sxx(0, a) / s0 [-] | Q8, 1920 cells | 3.02208 | 3 | 7.4e-03 | 2e-02 |
| Plate with hole, W/a = 20, uniform tension (reference: infinite plate) | syy(a, 0) / s0 [-] | Q8, 1920 cells | -1.01738 | -1 | 1.7e-02 | 3e-02 |
| Plate with hole, Kirsch tractions on boundary | Kt = sxx(0, a) / s0 [-] | Q8, 512 cells | 3.00706 | 3 | 2.4e-03 | 5e-03 |
| Thick cylinder (Lame), internal pressure | u_r at r = a [-] | Q8 16x32, plane strain | 0.00190667 | 0.00190667 | 1.6e-07 | 1e-04 |
| Thick cylinder (Lame), internal pressure | u_r at r = b [-] | Q8 16x32, plane strain | 0.00121333 | 0.00121333 | 1.9e-07 | 1e-04 |
| Thick cylinder (Lame), internal pressure | hoop stress at r = a [-] | Q8 16x32, plane strain | 1.66837 | 1.66667 | 1.0e-03 | 1e-02 |
| Thick cylinder (Lame), internal pressure | radial stress at r = a [-] | Q8 16x32, plane strain | -0.995876 | -1 | 4.1e-03 | 2e-02 |

Notes on the set-ups:

- Pratt truss: 4 panels of 3 m, height 4 m, 10 kN at each inner bottom joint;
  exact forces from the method of joints (joints L0, L1, U1, L2 and symmetry).
  Tripod: oblique load at the apex, exact forces from joint equilibrium.
- Plane-stress cantilever: L/D = 8, parabolic end shear with resultant P.
  The analytical displacements are prescribed on x = 0 (the Timoshenko-Goodier
  support condition is a point constraint, so this is the consistent way to
  make the elasticity solution the exact solution of the FE problem). With
  every root node fixed instead (the usual engineering idealisation) the tip
  deflection is 0.15 % below Timoshenko-Goodier on the 32 x 4 Q8 mesh of the
  table and 0.08 % on 512 x 64; T6 gives 0.15 % and 0.08 % on the same meshes
  (`results/cantilever_full_clamp.json`). The drop from 0.15 % to 0.08 % is
  discretisation error from the singular stresses at the clamped corners, so
  about 0.08 % is the effect of the support condition itself.
- Plate with a hole: quarter model, symmetry on x = 0 and y = 0, uniform
  traction on x = W. The tolerance on Kt covers the finite-size effect
  quantified in `results/plate_with_hole.json`.
- Thick cylinder: a = 1, b = 2, internal pressure, quarter model with
  symmetry, plane strain.

Other tests (109 in total, `make test` runs them in a few seconds): quadrature
exactness, shape-function partition of unity, Kronecker property and
finite-difference derivatives, stiffness symmetry and exactly three zero
eigenvalues per element, rigid-body motion stress-free, load resultants,
reaction balance (force and moment), mechanism detection, frame diagrams
(V = dM/dx, zero end moments at pins), rotation invariance of a 3D truss,
self-consistency of the analytical solutions (strain from the displacement
field equals compliance times stress, zero divergence, boundary conditions),
and convergence rates on small meshes.

## Quick start

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
# (or both steps at once: make install, or make install PYTHON=/path/to/python3.11)
make all          # tests + validation + convergence + plate + structures (about 100 s)
make test         # pytest only
```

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
stress = sol.nodal_stress()          # (n_nodes, 3): sxx, syy, sxy
vm = sol.von_mises_nodal()
```

## Repository layout

```
femsolver/
  elements/shapes.py   T3, T6, Q4, Q8 reference elements, edges, stress extrapolation
  elements/truss.py    2D/3D bars
  elements/frame.py    2D Euler-Bernoulli frames, member loads, N/V/M diagrams
  solid2d.py           plane elasticity: stiffness, loads, stresses, error norms
  solver.py            sparse assembly, Dirichlet partitioning, reactions
  mesh.py              Mesh class, mapped/structured generators, merging
  quadrature.py        Gauss rules (line, square, triangle)
  materials.py         plane stress / plane strain, von Mises
  analytical.py        Timoshenko-Goodier, Kirsch, Lame
  problems.py          set-ups shared by tests, examples and the study
  benchmarks.py        validation cases with tolerances
  convergence.py       convergence studies and rate fitting
  plotting.py          mesh / contour helpers (matplotlib)
examples/              scripts behind every JSON file and figure
tests/                 pytest suite (run in CI)
results/               raw outputs (JSON, Markdown table)
docs/images/           figures
```

## Limitations

- Linear, static, small strain, isotropic material only. No dynamics,
  buckling, plasticity, contact or geometric nonlinearity.
- 2D continuum only (plus 3D trusses); no 3D solid elements, no shells.
- Full integration only: Q4/T3 lock in bending (see the cantilever rows); no
  incompatible-mode, B-bar or reduced-integration elements.
- Euler-Bernoulli frames: no shear deformation, no member releases (hinges),
  no second-order effects.
- One element type per mesh; structured mapped meshes only (no unstructured
  mesher, no import of external meshes).
- Direct sparse solve (SuperLU) only. The largest runs here (185,730 to
  264,450 dofs) take 15 to 21 s each; much larger models would need an
  iterative solver.
- Stress recovery is Gauss-point extrapolation plus averaging; no
  superconvergent patch recovery or error estimator for adaptivity.

## Data sources and references

No external data is used; every reference value comes from a closed-form
solution implemented in `femsolver/analytical.py` or `femsolver/benchmarks.py`.

- S. P. Timoshenko, J. N. Goodier. *Theory of Elasticity*, 3rd ed. McGraw-Hill, 1970.
- C. E. Augarde, A. J. Deeks. The use of Timoshenko's exact solution for a
  cantilever beam in adaptive analysis. *Finite Elements in Analysis and
  Design* 44 (2008) 595-601.
- G. Kirsch. Die Theorie der Elastizität und die Bedürfnisse der
  Festigkeitslehre. *Zeitschrift des Vereines deutscher Ingenieure* 42 (1898)
  797-807.
- G. Lamé. *Leçons sur la théorie mathématique de l'élasticité des corps
  solides.* Paris, 1852.
- J. R. Barber. *Elasticity*, 3rd ed. Springer, 2010 (Kirsch displacement field).
- R. H. MacNeal, R. L. Harder. A proposed standard set of problems to test
  finite element accuracy. *Finite Elements in Analysis and Design* 1 (1985) 3-20.
- R. B. Heywood. *Designing by Photoelasticity.* Chapman and Hall, 1952.
- D. A. Dunavant. High degree efficient symmetrical Gaussian quadrature rules
  for the triangle. *Int. J. Numer. Meth. Eng.* 21 (1985) 1129-1148.

## License

MIT, see [LICENSE](LICENSE).
