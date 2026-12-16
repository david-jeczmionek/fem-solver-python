"""Q9 and QM6 next to T3, Q4, T6 and Q8: distorted meshes and locking.

1. The cantilever of the convergence study, meshed once with rectangles and once
   with trapezoids that stay trapezoids under refinement
   (``femsolver.mesh.trapezoidal_rectangle``). Serendipity Q8 is expected to
   lose an order on the trapezoids (Arnold, Boffi and Falk 2002); the
   Lagrange Q9 and the triangles are not.
2. The two locking studies of ``results/locking.json`` (elongated elements in
   bending, plane strain as nu -> 0.5), run for QM6 and Q9 with the same set-ups.

Writes results/distorted_mesh.json, results/locking_qm6_q9.json and
docs/images/distorted_mesh.png.
"""

from __future__ import annotations

import _common  # noqa: F401  (sets the Agg backend before pyplot is imported)
import matplotlib.pyplot as plt
from _common import save, write_json
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from femsolver import problems
from femsolver.convergence import (
    THEORETICAL,
    aspect_ratio_study,
    fit_rate,
    incompressibility_study,
    step_rates,
)
from femsolver.plotting import BLUE, GREY, ORANGE, plot_mesh

ELEMENTS = ["T3", "Q4", "QM6", "T6", "Q8", "Q9"]
# ny, with nx = 8 ny (L / D = 8). The quadratic elements stop at ny = 32: at 64 their L2
# error reaches the round-off of the solve (the same limit as in convergence_cantilever.json).
MESHES = {1: [2, 4, 8, 16, 32, 64], 2: [2, 4, 8, 16, 32]}
OFFSET = 0.25  # interior grid lines move by +-0.25 cell heights
N_FIT = 3
STYLE = {
    "T3": dict(color=BLUE, ls="--", marker="^", mfc="white"),
    "Q4": dict(color=BLUE, ls="-", marker="s", mfc="white"),
    "QM6": dict(color=BLUE, ls="-", marker="D"),
    "T6": dict(color=ORANGE, ls="--", marker="^", mfc="white"),
    "Q8": dict(color=ORANGE, ls="-", marker="s", mfc="white"),
    "Q9": dict(color=ORANGE, ls="-", marker="D"),
}


def study(element: str, offset: float) -> dict:
    rows = []
    for ny in MESHES[THEORETICAL[element][0]]:
        pr = problems.cantilever(element, ny, trapezoid_offset=offset)
        e, ref = pr.solution.energy_error(pr.exact.stress)
        l2, l2ref = pr.solution.l2_error(pr.exact.displacement)
        rows.append(
            {
                "ny": ny,
                "nx": 8 * ny,
                "h": pr.exact.D / ny,
                "n_dofs": pr.model.n_dofs,
                "energy_error_rel": e / ref,
                "l2_error_rel": l2 / l2ref,
            }
        )
    h = [r["h"] for r in rows]
    out = {"theory": dict(zip(("energy", "l2"), THEORETICAL[element]))}
    for k in ("energy", "l2"):
        err = [r[f"{k}_error_rel"] for r in rows]
        out[f"rate_{k}"] = fit_rate(h[-N_FIT:], err[-N_FIT:])
        out[f"step_rates_{k}"] = step_rates(h, err)
    out["rows"] = rows
    return out


def axis_format(ax) -> None:
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="both", alpha=0.25)


def main() -> None:
    meshes = {
        "rectangles": {el: study(el, 0.0) for el in ELEMENTS},
        "trapezoids": {el: study(el, OFFSET) for el in ELEMENTS},
    }
    write_json(
        "distorted_mesh.json",
        {
            "problem": (
                "plane-stress cantilever, L/D = 8, parabolic end shear, "
                "exact displacements on x = 0"
            ),
            "trapezoids": (
                f"interior grid lines y = const moved by (-1)^(i+j) x {OFFSET} cell heights, "
                "so every cell is a trapezoid at every refinement; straight mid-side nodes"
            ),
            "h_definition": "D / ny",
            "q8_on_trapezoids_expected": {
                "energy": 1,
                "l2": 2,
                "source": "Arnold, Boffi and Falk 2002: serendipity of degree 2 on such "
                "mesh sequences approximates at O(h) in H1 and O(h^2) in L2",
            },
            "rate_fit": f"least squares on the {N_FIT} finest meshes",
            **meshes,
        },
    )
    for kind, res in meshes.items():
        print(kind, {el: [round(x, 2) for x in r["step_rates_energy"]] for el, r in res.items()})

    lock = {
        "aspect_ratio_cantilever": {
            "description": "as in results/locking.json: 2 elements through the depth, "
            "tip deflection / exact (elasticity solution prescribed at the root)",
            "rows": {el: aspect_ratio_study(el, [1, 2, 4, 8]) for el in ("QM6", "Q9")},
        },
        "incompressibility_cylinder": {
            "description": "as in results/locking.json: plane-strain Lamé cylinder, 16 x 32 "
            "cells, relative error of u_r(a)",
            "rows": {
                el: incompressibility_study(el, [0.3, 0.49, 0.499, 0.4999]) for el in ("QM6", "Q9")
            },
        },
    }
    write_json("locking_qm6_q9.json", lock)

    widths = {"width_ratios": [1, 1.3, 1.3]}
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.4), constrained_layout=True, gridspec_kw=widths)
    ax = axs[0]
    m = problems.cantilever("Q8", 4, trapezoid_offset=OFFSET).mesh
    plot_mesh(ax, m, colors="k", linewidths=0.6)
    ax.plot(*m.nodes.T, "o", ms=2, color=ORANGE)
    ax.set_xlim(-0.05, 2.05)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_title("Trapezoids (first quarter of the ny = 4 Q8 mesh)", fontsize=9.5)
    for ax, key, label in (
        (axs[1], "energy", r"$\|u-u_h\|_E \,/\, \|u\|_E$ [-]"),
        (axs[2], "l2", r"$\|u-u_h\|_{L_2} \,/\, \|u\|_{L_2}$ [-]"),
    ):
        for el in ("Q4", "QM6", "T6", "Q8", "Q9"):
            res = meshes["trapezoids"][el]
            h = [r["h"] for r in res["rows"]]
            ax.loglog(
                h,
                [r[f"{key}_error_rel"] for r in res["rows"]],
                lw=1.4,
                ms=5,
                label=f"{el}: {res[f'rate_{key}']:.2f}",
                **STYLE[el],
            )
        rect = meshes["rectangles"]["Q8"]
        ax.loglog(
            [r["h"] for r in rect["rows"]],
            [r[f"{key}_error_rel"] for r in rect["rows"]],
            color=GREY,
            ls=":",
            lw=1.2,
            label=f"Q8 on rectangles: {rect[f'rate_{key}']:.2f}",
        )
        ax.set_xlabel("element size h / D [-]")
        ax.set_ylabel(label)
        axis_format(ax)
        ax.legend(loc="lower right", fontsize=8)
    axs[1].set_title("Energy norm on trapezoids (fitted rate; Q8 expected 1)", fontsize=9.5)
    axs[2].set_title("L2 displacement on trapezoids (Q8 expected 2)", fontsize=9.5)
    fig.suptitle("Cantilever on trapezoidal meshes: serendipity Q8 loses an order, Q9 does not")
    save(fig, "distorted_mesh.png")


if __name__ == "__main__":
    main()
