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
