# Q9, QM6 and distorted meshes

`make elements` (`examples/element_study.py`) writes `results/distorted_mesh.json`,
`results/locking_qm6_q9.json` and `docs/images/distorted_mesh.png`. Every number below is
checked against those files by `tests/test_readme_numbers.py`.

## The two added elements

- **Q9**, the 9-node biquadratic Lagrange quadrilateral: the Q8 nodes plus a centre node, 3x3
  Gauss points. Its space contains every complete quadratic on any bilinearly mapped cell.
- **QM6**, the 4-node quadrilateral with incompatible modes: Q4 plus the internal modes
  1 - xi^2 and 1 - eta^2 for each displacement component (Wilson et al. 1973). Their strains
  use the Jacobian at the cell centre, scaled by detJ(0) / detJ (Taylor, Beresford and Wilson
  1976), so they integrate to zero over any cell and the element passes the patch test on the
  distorted MacNeal-Harder patch (`tests/test_solid2d.py`). The four mode amplitudes are
  condensed out cell by cell; stresses and error norms recover them from the nodal
  displacements, and a test checks that the condensed solve equals the full one. The L2
  error uses the conforming (Q4) part of the displacement.

## Trapezoidal meshes

Serendipity Q8 reaches order 2 only on meshes whose cells tend to parallelograms under
refinement. On a sequence where every cell stays a trapezoid, its space no longer contains
all quadratics and the energy-norm order drops to 1 and the L2 order to 2 (Arnold, Boffi and
Falk 2002). `femsolver.mesh.trapezoidal_rectangle` builds such a sequence: each interior grid
line y = const moves up or down by a quarter of the cell height, alternating from node to node
and from line to line, so every cell keeps its two vertical sides but has top and bottom edges
that are not parallel, at the same angle on every level. The cantilever of the convergence study
(L/D = 8, exact displacements at the root) is solved on rectangles and on these trapezoids with
the same cell counts, ny = 2 to 64 for the linear elements and 2 to 32 for the quadratic ones
(at 64 the quadratic L2 error reaches the round-off of the solve). Rates are fitted on the three
finest meshes.

![Cantilever on trapezoidal meshes](images/distorted_mesh.png)

| Element | Energy rate, rectangles / trapezoids | L2 rate, rectangles / trapezoids | Energy error at ny = 32, rectangles / trapezoids |
|---|---|---|---|
| T3 | 1.00 / 1.00 | 1.99 / 1.99 | 5.8e-2 / 5.6e-2 |
| Q4 | 1.00 / 0.99 | 2.00 / 1.99 | 2.2e-2 / 2.9e-2 |
| QM6 | 1.00 / 0.98 | 2.00 / 1.94 | 3.6e-3 / 2.3e-2 |
| T6 | 1.99 / 1.97 | 3.52 / 3.20 | 6.9e-5 / 8.3e-5 |
| Q8 | 2.00 / 0.97 | 3.03 / 1.77 | 4.2e-5 / 9.6e-4 |
| Q9 | 2.00 / 1.96 | 3.03 / 3.00 | 4.2e-5 / 7.9e-5 |

- **Q8 loses an order, as predicted.** Its energy step rates on the trapezoids are
  1.05, 1.02, 0.97 and 0.97, against 2.00 on rectangles: energy rate 0.97 against 1.96 for Q9.
  Its L2 rate is still rising towards the predicted 2. At ny = 32 its energy error is
  12 times that of Q9 on the same mesh.
- **Q9 and T6 keep their orders.** Q9 contains the biquadratics, T6 cells are affine (straight
  sides), so both stay at 2 and 3. On distorted quadrilateral meshes Q9 is the quadratic
  element to use.
- **The linear elements keep order 1.** QM6 keeps its order but loses most of its advantage
  over Q4: on rectangles its incompatible modes represent the bending of the beam, on trapezoids
  they do so only in part, so its error at ny = 32 moves close to that of Q4.
- The T6 L2 rate on rectangles (3.52) is above theory for the same reason as on the cantilever in [results.md](results.md#convergence):
  the fit is on ny = 8 to 32, before the asymptotic range.

## Locking

The two locking studies of `results/locking.json`, run for QM6 and Q9 with the same set-ups,
are in the table of [results.md](results.md#locking), with the reading per element and per
kind of locking. QM6 removes most of both kinds of Q4 locking: at element aspect ratio 8 its
tip deflection is 0.938 of the exact one where Q4 gives 0.143, and at nu = 0.4999 its error in
u_r(a) is 8.1e-4 where Q4's is 0.50. Q9 behaves like Q8: both lose little in bending, and both
lock volumetrically from a small error.
