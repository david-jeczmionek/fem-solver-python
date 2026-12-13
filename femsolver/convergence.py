"""Mesh-convergence studies on problems with exact solutions.

A priori estimates for elements of polynomial order p on quasi-uniform meshes
with a smooth solution:

    ||u - u_h||_E  = O(h^p)        (energy norm)
    ||u - u_h||_L2 = O(h^(p + 1))  (displacement)

so T3/Q4 should show rates 1 and 2, T6/Q8 rates 2 and 3.
"""

from __future__ import annotations

import time

import numpy as np

from . import problems

THEORETICAL = {"T3": (1, 2), "Q4": (1, 2), "T6": (2, 3), "Q8": (2, 3)}


def fit_rate(h: np.ndarray, err: np.ndarray) -> float:
    """Least-squares slope of log(err) against log(h)."""
    h, err = np.asarray(h, float), np.asarray(err, float)
    return float(np.polyfit(np.log(h), np.log(err), 1)[0])


def cantilever_study(element: str, ny_list: list[int]) -> list[dict]:
    rows = []
    for ny in ny_list:
        t0 = time.perf_counter()
        pr = problems.cantilever(element, ny)
        e, ref = pr.solution.energy_error(pr.exact.stress)
        l2, l2ref = pr.solution.l2_error(pr.exact.displacement)
        rows.append(
            {
                "element": element,
                "ny": ny,
                "nx": int(round(ny * pr.exact.L / pr.exact.D)),
                "h": pr.exact.D / ny,
                "n_dofs": pr.model.n_dofs,
                "energy_error_rel": e / ref,
                "l2_error_rel": l2 / l2ref,
                "seconds": time.perf_counter() - t0,
            }
        )
    return rows


def kirsch_study(element: str, n_list: list[int]) -> list[dict]:
    rows = []
    for n in n_list:
        t0 = time.perf_counter()
        pr = problems.kirsch_exact_traction(element, n)
        e, ref = pr.solution.energy_error(pr.exact.stress)
        l2, l2ref = pr.solution.l2_error(pr.exact.displacement)
        top = problems.node_at(pr.mesh, (0.0, pr.exact.a))
        kt = float(pr.solution.nodal_stress()[top, 0] / pr.exact.s0)
        rows.append(
            {
                "element": element,
                "n": n,
                "h": pr.mesh.size(),
                "n_dofs": pr.model.n_dofs,
                "energy_error_rel": e / ref,
                "l2_error_rel": l2 / l2ref,
                "kt": kt,
                "kt_error_rel": abs(kt - 3.0) / 3.0,
                "seconds": time.perf_counter() - t0,
            }
        )
    return rows


def lame_study(element: str, n_list: list[int]) -> list[dict]:
    rows = []
    for n in n_list:
        pr = problems.thick_cylinder(element, n, 2 * n)
        e, ref = pr.solution.energy_error(pr.exact.stress)
        l2, l2ref = pr.solution.l2_error(pr.exact.displacement)
        rows.append(
            {
                "element": element,
                "n_r": n,
                "h": pr.mesh.size(),
                "n_dofs": pr.model.n_dofs,
                "energy_error_rel": e / ref,
                "l2_error_rel": l2 / l2ref,
            }
        )
    return rows


def full_clamp_study(element: str, ny_list: list[int]) -> list[dict]:
    """Tip deflection of the cantilever with every root node fixed, against Timoshenko-Goodier.

    The fully clamped root has singular stresses at its two corners, so the
    difference from the analytical tip deflection mixes the effect of the
    support condition with discretisation error; refining separates the two.
    """
    rows = []
    for ny in ny_list:
        t0 = time.perf_counter()
        pr = problems.cantilever(element, ny, clamp="full")
        tip = problems.node_at(pr.mesh, (pr.exact.L, 0.0))
        v, v_ref = float(pr.solution.displacement[tip, 1]), pr.exact.tip_deflection()
        rows.append(
            {
                "element": element,
                "ny": ny,
                "nx": int(round(ny * pr.exact.L / pr.exact.D)),
                "n_dofs": pr.model.n_dofs,
                "tip_deflection": v,
                "tip_deflection_timoshenko_goodier": v_ref,
                "relative_difference": (v_ref - v) / v_ref,
                "seconds": time.perf_counter() - t0,
            }
        )
    return rows
