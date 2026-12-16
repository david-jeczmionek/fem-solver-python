"""Superconvergent patch recovery and the Zienkiewicz-Zhu error estimator.

For each element and mesh: the exact relative energy-norm error, the ZZ
estimate eta of it, the effectivity index eta / error, and how much closer the
recovered stresses are to the exact ones than the raw finite element stresses,
||sigma - sigma*||_E / ||sigma - sigma_h||_E. Problems with exact solutions:
the cantilever on rectangles and on trapezoids, and the plate with a hole
under Kirsch tractions (curved boundary, graded mesh). Also compares the
recovered and the extrapolated nodal stresses at the inner wall of the Lamé
cylinder of the validation table.

Writes results/error_estimator.json and docs/images/error_estimator.png.
"""

from __future__ import annotations

import _common  # noqa: F401  (sets the Agg backend before pyplot is imported)
import matplotlib.pyplot as plt
from _common import save, write_json
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from femsolver import problems
from femsolver.convergence import cell_size
from femsolver.plotting import BLUE, GREY, ORANGE
from femsolver.recovery import recover_stress, recovered_error, zz_estimate

ELEMENTS = ["T3", "Q4", "QM6", "T6", "Q8", "Q9"]
STYLE = {
    "T3": dict(color=BLUE, ls="--", marker="^", mfc="white"),
    "Q4": dict(color=BLUE, ls="-", marker="s", mfc="white"),
    "QM6": dict(color=BLUE, ls="-", marker="D"),
    "T6": dict(color=ORANGE, ls="--", marker="^", mfc="white"),
    "Q8": dict(color=ORANGE, ls="-", marker="s", mfc="white"),
    "Q9": dict(color=ORANGE, ls="-", marker="D"),
}
PROBLEMS = {
    "cantilever_rectangles": (lambda el, n: problems.cantilever(el, n), [2, 4, 8, 16, 32]),
    "cantilever_trapezoids": (
        lambda el, n: problems.cantilever(el, n, trapezoid_offset=0.25),
        [2, 4, 8, 16, 32],
    ),
    "kirsch": (lambda el, n: problems.kirsch_exact_traction(el, n), [4, 8, 16, 32, 64]),
}


def row(pr, n: int) -> dict:
    sol = pr.solution
    err, ref = sol.energy_error(pr.exact.stress)
    s_star = recover_stress(sol)
    eta, _ = zz_estimate(sol, s_star)
    return {
        "n": n,
        "h": cell_size(pr.mesh),
        "n_dofs": pr.model.n_dofs,
        "error_rel": err / ref,
        "eta_rel": eta / ref,
        "effectivity": eta / err,
        "recovered_over_fe_error": recovered_error(sol, pr.exact.stress, s_star) / err,
    }


def inner_wall(el: str) -> dict:
    """Stresses at (a, 0) of the 16 x 32 Lamé cylinder: extrapolated + averaged against SPR."""
    pr = problems.thick_cylinder(el, 16, 32)
    ex = pr.exact
    i = problems.node_at(pr.mesh, (ex.a, 0.0))
    hoop, radial = float(ex.hoop_stress(ex.a)), -ex.p
    out = {"element": el}
    for name, s in (
        ("extrapolated", pr.solution.nodal_stress()),
        ("spr", recover_stress(pr.solution)),
    ):
        out[f"hoop_error_rel_{name}"] = abs(s[i, 1] - hoop) / abs(hoop)
        out[f"radial_error_rel_{name}"] = abs(s[i, 0] - radial) / abs(radial)
    return out


def main() -> None:
    out = {}
    for name, (build, sizes) in PROBLEMS.items():
        out[name] = {el: [row(build(el, n), n) for n in sizes] for el in ELEMENTS}
        print(name, {el: [round(r["effectivity"], 3) for r in rr] for el, rr in out[name].items()})
    write_json(
        "error_estimator.json",
        {
            "method": (
                "SPR (Zienkiewicz-Zhu 1992): complete polynomial of the element degree fitted "
                "to the stresses at the Gauss p x p points (quads) or the centroid / 3 points "
                "(triangles) of the cells around each interior vertex"
            ),
            "effectivity": "eta / ||u - u_h||_E, eta = ||sigma* - sigma_h||_E",
            "n": "ny for the cantilever, elements per block side for the plate with a hole",
            "h_definition": "cell side sqrt(area per quad), two triangles per quad",
            **out,
            "lame_inner_wall": {
                "description": "plane-strain Lamé cylinder, 16 x 32 cells, stresses at r = a, "
                "theta = 0: Gauss-point extrapolation plus averaging against SPR",
                "rows": [inner_wall(el) for el in ELEMENTS],
            },
        },
    )

    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True, sharey=True)
    titles = {
        "cantilever_rectangles": "Cantilever, rectangles",
        "cantilever_trapezoids": "Cantilever, trapezoids",
        "kirsch": "Plate with a hole, Kirsch tractions",
    }
    for ax, (name, res) in zip(axs, out.items()):
        for el, rr in res.items():
            ax.semilogx(
                [r["h"] for r in rr],
                [r["effectivity"] for r in rr],
                lw=1.4,
                ms=5,
                label=el,
                **STYLE[el],
            )
        ax.axhline(1.0, color=GREY, lw=0.8, ls=":")
        ax.set_title(titles[name], fontsize=9.5)
        ax.set_xlabel("cell size h [-]")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, which="both", alpha=0.25)
    axs[0].set_ylabel(r"effectivity $\eta \,/\, \|u-u_h\|_E$ [-]")
    axs[0].legend(loc="lower right", ncol=2)
    fig.suptitle("Zienkiewicz-Zhu error estimator: effectivity index against mesh size")
    save(fig, "error_estimator.png")


if __name__ == "__main__":
    main()
