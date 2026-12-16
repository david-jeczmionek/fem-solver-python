# Patch recovery and the Zienkiewicz-Zhu error estimator

`femsolver/recovery.py` implements superconvergent patch recovery (SPR) and the error estimator
built on it (Zienkiewicz and Zhu 1992). `make estimator` (`examples/error_estimator.py`) writes
`results/error_estimator.json` and `docs/images/error_estimator.png`; every number below is
checked against that file by `tests/test_readme_numbers.py`.

## Method

- Around each interior vertex, a complete polynomial of the element degree (linear for T3, Q4,
  QM6; quadratic for T6, Q8, Q9) is fitted by least squares to the stresses at the sampling
  points of the cells that share the vertex: Gauss p x p points on quadrilaterals, the centroid
  (T3) or the three degree-2 points (T6) on triangles.
- The patch polynomial is evaluated at every node of the patch, and a node reached by several
  patches takes the mean, so boundary and mid-side nodes are covered by the patches of nearby
  interior vertices. A node that no interior patch reaches (a domain corner of some triangle
  meshes) gets a patch of its own, grown ring by ring until the fit is determined.
- The recovered stress sigma* is interpolated with the element shape functions. The estimate of
  the energy-norm error is eta = ||sigma* - sigma_h||_E; its effectivity index is
  eta / ||u - u_h||_E, with the true error computed from the exact solution.
- Tests: the recovery is exact for any stress field the patch polynomial contains (constant
  stress for the linear elements, linear stress for the quadratic ones, also on trapezoids for
  T6 and Q9), every node gets a value, and the effectivity on a small cantilever is within 5%
  of 1.

## Effectivity

![Effectivity index](images/error_estimator.png)

Effectivity index on the finest mesh of each study, and in brackets the energy norm of
sigma - sigma* over that of sigma - sigma_h (how much closer the recovered stress is to the
exact one). Cantilever ny = 32 (L/D = 8), plate with a hole n = 64 elements per block side:

| Element | Cantilever, rectangles | Cantilever, trapezoids | Plate with a hole, Kirsch tractions |
|---|---|---|---|
| T3 | 0.998 (0.058) | 1.001 (0.061) | 0.995 (0.071) |
| Q4 | 1.000 (0.022) | 0.999 (0.040) | 0.994 (0.073) |
| QM6 | 0.999 (0.031) | 1.000 (0.046) | 0.993 (0.080) |
| T6 | 1.020 (0.038) | 0.996 (0.066) | 1.003 (0.098) |
| Q8 | 1.000 (0.001) | 1.000 (0.026) | 0.974 (0.112) |
| Q9 | 1.000 (0.001) | 0.990 (0.097) | 0.974 (0.113) |

- **The estimator is asymptotically exact on these problems.** The bracketed ratio falls under
  refinement for every element on the plate and for the linear elements everywhere, so the
  effectivity tends to 1.
- **The quadratic cantilever is an easy case.** Its exact stress is a quadratic polynomial, so
  the quadratic patch fit reproduces it almost exactly on rectangles (ratio 0.001).
- **Where the ratio stops falling, the effectivity stays a little off 1.** T6 sampled at its
  degree-2 points on the rectangles (1.020) and Q9 on the trapezoids (0.990) keep a ratio of a
  few per cent: those points are not superconvergent there.
- **Coarse meshes around the hole are where it misleads.** On the coarsest plate mesh
  (n = 4) Q8 overestimates the error by 61%, because the patch fits at the curved, graded
  boundary are poor.

## Nodal stresses at the cylinder wall

The Lamé cylinder of the validation table (plane strain, 16 x 32 cells), relative error of the
stresses at r = a, theta = 0, from Gauss-point extrapolation plus averaging (what
`Solution.nodal_stress` returns) and from SPR:

| Element | Hoop stress error, extrapolated / SPR | Radial stress error, extrapolated / SPR |
|---|---|---|
| T3 | 3.8e-2 / 6.1e-3 | 1.2e-1 / 5.4e-2 |
| Q4 | 3.3e-2 / 3.4e-3 | 1.4e-1 / 6.4e-3 |
| QM6 | 1.7e-2 / 3.1e-3 | 8.1e-2 / 5.9e-3 |
| T6 | 1.2e-3 / 3.1e-4 | 2.2e-3 / 4.5e-4 |
| Q8 | 1.0e-3 / 4.9e-4 | 4.1e-3 / 7.9e-4 |
| Q9 | 1.0e-3 / 4.9e-4 | 4.2e-3 / 7.9e-4 |

SPR is not used to drive adaptive refinement: there is no adaptive mesher here.
