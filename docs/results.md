# Results in detail

The README gives the headline numbers; this page has the tables, figures and discussion behind
them. Every number is read from the committed `results/*.json` files and checked by
`tests/test_readme_numbers.py`.

## Structures and patch tests

- **Trusses and frames are exact to round-off.** The Hermite cubics are the homogeneous solutions of EI v'''' = 0, so with consistent load vectors the nodal displacements and member end forces of an Euler-Bernoulli beam are exact for any number of elements. The largest observed error is 3.5e-13 (inclined cantilever; tolerances in [verification.md](verification.md)). A fixed-base portal frame matches a slope-deflection solution to 4.8e-8, the limit set by making its members axially rigid.
- **The patch tests pass for all four continuum elements** on the MacNeal-Harder distorted patch, with prescribed displacements and with consistent edge tractions (errors at the 1e-14 level). The patch test confirms consistency: a constant stress state is reproduced. The convergence orders come from the convergence study, not from the patch test.
## Convergence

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

![Convergence on curved domains](images/convergence_curved.png)

*Left and middle: energy-norm error on the plate with a hole and the Lamé cylinder. Right: L2 error on the cylinder, curved against straight-sided T6/Q8 edges.*

## Locking

Q4 and T3 converge at the optimal rates on the square-cell cantilever: Q4 on 64 x 8 is 0.75% off the Timoshenko-Goodier tip deflection and T3 on 128 x 16 is 1.3% off, which is ordinary discretisation error. Two studies look for the two kinds of locking, all elements fully integrated (`results/locking.json`; QM6 and Q9 in `results/locking_qm6_q9.json`):

| Element | Tip deflection / exact, 2 elements through the depth, element aspect ratio 1 / 2 / 4 / 8 | Relative error of u_r(a), Lamé cylinder 16 x 32, nu = 0.3 / 0.49 / 0.499 / 0.4999 |
|---|---|---|
| T3 | 0.544 / 0.376 / 0.172 / 0.059 | 8.1e-3 / 8.8e-2 / 0.37 / 0.63 |
| Q4 | 0.893 / 0.712 / 0.394 / 0.143 | 8.3e-4 / 1.0e-2 / 9.2e-2 / 0.50 |
| QM6 | 0.999 / 0.996 / 0.985 / 0.938 | 5.3e-4 / 7.9e-4 / 8.1e-4 / 8.1e-4 |
| T6 | 1.000 / 0.999 / 0.994 / 0.956 | 1.7e-5 / 9.5e-5 / 2.5e-4 / 4.1e-4 |
| Q8 | 1.000 / 1.000 / 0.997 / 0.968 | 1.6e-7 / 4.1e-6 / 4.1e-5 / 4.1e-4 |
| Q9 | 1.000 / 1.000 / 0.997 / 0.969 | 2.8e-7 / 4.2e-6 / 4.2e-5 / 4.1e-4 |

- **Shear locking (bending with elongated elements).** With two elements through the depth, T3 and Q4 lose most of the tip deflection as the elements get longer: 0.059 and 0.143 of the exact value at aspect ratio 8. T6, Q8 and Q9 keep 0.956, 0.968 and 0.969 there, QM6 0.938. QM6 removes most of the Q4 loss, but it is the furthest from exact of these four at every aspect ratio.
- **Volumetric locking (plane strain as nu approaches 0.5).** T3 and Q4 lock: their u_r(a) error grows from 8.1e-3 and 8.3e-4 at nu = 0.3 to 0.63 and 0.50 at nu = 0.4999. Q8 and Q9 lock too, from a much smaller error: theirs grows by 9.8 to 10.1 times for each tenfold step of 0.5 - nu (nu = 0.49, 0.499, 0.4999), in proportion to the bulk modulus, and by about 2,500 and 1,500 times from nu = 0.3, to 4.1e-4 at nu = 0.4999; the last step shows no sign of levelling off. T6 grows 24 times from nu = 0.3, 1.6 times in the last step. QM6 is the only element whose error does not grow near the limit: 5.3e-4 at nu = 0.3, 7.9e-4 at 0.49 and 8.1e-4 at 0.499 and 0.4999. On this mesh that is still about twice the error of T6, Q8 and Q9 at nu = 0.4999.
- No element is locking-free in both studies: QM6 does not lock volumetrically on this test, and T6, Q8 and Q9 lose the least in bending. B-bar, reduced-integration and mixed elements are not implemented.

## Distorted meshes

- **On distorted meshes Q8 loses an order; Q9 and T6 do not.** On a cantilever mesh of trapezoids that stay trapezoids under refinement, serendipity Q8 falls to energy rate 0.97 against 1.96 for Q9, as Arnold, Boffi and Falk (2002) predict; T6 and the linear elements keep their orders. DOLFINx's serendipity element gives the same Q8 solution on these trapezoids (to 2.3e-11), so the loss belongs to the element space, not to this code. Set-up, table and figure in [elements.md](elements.md).

## Plate with a hole

- **Finite plates are not Kirsch plates.** Kt = sxx(0, a) / s0 on the 48 x 80 Q8 mesh (48 x 80 elements per block, 7,680 cells, 46,786 dofs), from `results/plate_with_hole.json`:

  | W/a | 5 | 10 | 20 | 40 |
  |---|---|---|---|---|
  | Square plate | 3.360 | 3.086 | 3.022 | 3.006 |
  | Strip three times as long as it is wide | 3.153 | 3.036 | 3.009 | not run |
  | Heywood's long-strip fit | 3.140 | 3.032 | 3.008 | 3.002 |

  The mesh is not the cause of the excess over 3: at W/a = 20, refining from 3,058 to 185,730 dofs moves Kt from 3.0240 to 3.0213, and the 48 x 80 value is 1.6e-4 above the finest one. The square plate stays above Heywood's fit because its loaded edges are close to the hole; the long strip is 0.4% above the fit at W/a = 5 and closer at 10 and 20. With Kirsch tractions applied on the boundary instead, Q8 gives Kt = 3.0022 at n = 32.

![Plate with a hole](images/plate_hole_stress.png)

*Left: sxx near the hole at W/a = 20. Middle: sxx along x = 0 against Kirsch. Right: Kt against W/a for the square plate and the long strip, with Heywood's fit.*

## Stresses at boundaries

- **Nodal stresses at boundaries are the weakest output.** At the inner wall of the cylinder the Q8 16 x 32 hoop stress is off by 0.1% and the radial stress by 0.4%, while the displacements are within 2e-7. These are Gauss-point stresses extrapolated and averaged; superconvergent patch recovery (SPR) cuts the two errors to 4.9e-4 and 7.9e-4. The Zienkiewicz-Zhu error estimate built on it is within 2.6% of the true energy-norm error on the finest meshes of all three test problems, for all six elements ([recovery.md](recovery.md)).
