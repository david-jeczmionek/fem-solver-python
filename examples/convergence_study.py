"""Mesh-convergence study for T3, Q4, T6 and Q8.

Problems with exact solutions:
  * plane-stress cantilever (Timoshenko & Goodier), rectangular domain;
  * plate with a hole loaded by Kirsch tractions, curved boundary + stress raiser;
  * plane-strain thick cylinder (Lame), curved boundaries.

The two curved problems are also run with straight-sided T6/Q8 (mid-side nodes
on the chords) as a control, and two small studies measure locking (Q4/T3 with
elongated elements, T3/Q4/Q8 as nu approaches 0.5).

Also refines the fully clamped cantilever (not an exact-solution problem: the
clamped corners are singular) to separate the effect of the support condition
from mesh error.

Writes results/convergence_*.json, results/cantilever_full_clamp.json and
docs/images/convergence_*.png.
"""

from __future__ import annotations

import _common  # noqa: F401  (sets the Agg backend before pyplot is imported)
import matplotlib.pyplot as plt
import numpy as np
from _common import save, write_json
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from femsolver.convergence import (
    THEORETICAL,
    aspect_ratio_study,
    cantilever_study,
    fit_rate,
    full_clamp_study,
    incompressibility_study,
    kirsch_study,
    lame_study,
    step_rates,
)
from femsolver.plotting import BLUE, GREY, ORANGE

ELEMENTS = ["T3", "Q4", "T6", "Q8"]
STYLE = {
    "T3": dict(color=BLUE, ls="--", marker="^", mfc="white"),
    "Q4": dict(color=BLUE, ls="-", marker="s"),
    "T6": dict(color=ORANGE, ls="--", marker="^", mfc="white"),
    "Q8": dict(color=ORANGE, ls="-", marker="s"),
}
CANTILEVER_MESHES = {
    "T3": [2, 4, 8, 16, 32, 64],
    "Q4": [2, 4, 8, 16, 32, 64],
    "T6": [1, 2, 4, 8, 16, 32, 64],
    "Q8": [1, 2, 4, 8, 16, 32],
}
CURVED_MESHES = [4, 8, 16, 32, 64]
FULL_CLAMP_MESHES = [4, 8, 16, 32, 64]  # ny; ny = 4 is the validation-table mesh
N_FIT = 3  # rates are fitted on the three finest meshes


def summarise(rows: dict[str, list[dict]], keys: tuple[str, ...]) -> dict:
    out = {}
    for el, rr in rows.items():
        h = np.array([r["h"] for r in rr])
        out[el] = {
            f"rate_{k}": fit_rate(h[-N_FIT:], [r[f"{k}_error_rel"] for r in rr][-N_FIT:])
            for k in keys
        }
        out[el]["theory"] = dict(zip(("energy", "l2"), THEORETICAL[el]))
        for k in keys:
            out[el][f"step_rates_{k}"] = step_rates(h, [r[f"{k}_error_rel"] for r in rr])
    return out


def panel(ax, rows, key, rates, title, xlabel="element size h / D [-]"):
    for el in ELEMENTS:
        h = [r["h"] for r in rows[el]]
        e = [r[f"{key}_error_rel"] for r in rows[el]]
        p = THEORETICAL[el][0 if key == "energy" else 1]
        ax.loglog(
            h,
            e,
            label=f"{el}: fitted {rates[el][f'rate_{key}']:.2f} (theory {p})",
            lw=1.4,
            ms=5,
            **STYLE[el],
        )
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_title(title, fontsize=9.5)
    ax.legend(loc="lower right")
    ax.grid(True, which="both", alpha=0.25)


def main() -> None:
    cant = {el: cantilever_study(el, CANTILEVER_MESHES[el]) for el in ELEMENTS}
    cant_rates = summarise(cant, ("energy", "l2"))
    write_json(
        "convergence_cantilever.json",
        {
            "problem": (
                "plane-stress cantilever, L/D = 8, parabolic end shear, "
                "exact displacements on x = 0"
            ),
            "h_definition": (
                "cell side sqrt(area per quad): D / ny (square cells; triangles are split squares)"
            ),
            "rate_fit": f"least squares on the {N_FIT} finest meshes",
            "rates": cant_rates,
            "rows": cant,
        },
    )

    clamp = {el: full_clamp_study(el, FULL_CLAMP_MESHES) for el in ("Q8", "T6")}
    write_json(
        "cantilever_full_clamp.json",
        {
            "problem": (
                "plane-stress cantilever, L/D = 8, parabolic end shear, every node on x = 0 fixed"
            ),
            "relative_difference": "(tip deflection Timoshenko-Goodier - FE) / Timoshenko-Goodier",
            "rows": clamp,
        },
    )
    for el, rr in clamp.items():
        print(f"full clamp {el}:", [f"{r['relative_difference']:.3e}" for r in rr])

    kir = {el: kirsch_study(el, CURVED_MESHES) for el in ELEMENTS}
    lam = {el: lame_study(el, CURVED_MESHES) for el in ELEMENTS}
    kir_s = {el: kirsch_study(el, CURVED_MESHES, straight_sided=True) for el in ("T6", "Q8")}
    lam_s = {el: lame_study(el, CURVED_MESHES, straight_sided=True) for el in ("T6", "Q8")}
    kir_s_rates = summarise(kir_s, ("energy", "l2"))
    lam_s_rates = summarise(lam_s, ("energy", "l2"))
    kir_rates = summarise(kir, ("energy", "l2"))
    lam_rates = summarise(lam, ("energy", "l2"))
    write_json(
        "convergence_kirsch.json",
        {
            "problem": "quarter plate [0,5a]^2 with hole radius a, Kirsch tractions on outer edges",
            "h_definition": "cell side sqrt(area per quad), two triangles per quad",
            "rate_fit": f"least squares on the {N_FIT} finest meshes",
            "rates": kir_rates,
            "rows": kir,
            "straight_sided_control": {
                "description": "T6/Q8 with mid-side nodes on the chords instead of the hole arc",
                "rates": kir_s_rates,
                "rows": kir_s,
            },
        },
    )
    write_json(
        "convergence_lame.json",
        {
            "problem": "plane-strain thick cylinder a = 1, b = 2, internal pressure, quarter model",
            "h_definition": "cell side sqrt(area per quad), two triangles per quad",
            "rate_fit": f"least squares on the {N_FIT} finest meshes",
            "rates": lam_rates,
            "rows": lam,
            "straight_sided_control": {
                "description": (
                    "T6/Q8 with mid-side nodes on the chords instead of the cylinder arcs"
                ),
                "rates": lam_s_rates,
                "rows": lam_s,
            },
        },
    )

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    panel(axs[0], cant, "energy", cant_rates, "Cantilever: relative energy-norm error")
    panel(axs[1], cant, "l2", cant_rates, "Cantilever: relative L2 displacement error")
    axs[0].set_ylabel(r"$\|u-u_h\|_E \,/\, \|u\|_E$ [-]")
    axs[1].set_ylabel(r"$\|u-u_h\|_{L_2} \,/\, \|u\|_{L_2}$ [-]")
    fig.suptitle("Mesh convergence, plane-stress cantilever vs Timoshenko-Goodier (L/D = 8)")
    save(fig, "convergence_cantilever.png")

    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4), constrained_layout=True)
    xl = "cell size h / a [-]"
    panel(axs[0], kir, "energy", kir_rates, "Plate with hole (Kirsch tractions): energy", xl)
    panel(axs[1], lam, "energy", lam_rates, "Thick cylinder (Lamé), plane strain: energy", xl)
    for ax in axs[:2]:
        ax.set_ylabel(r"$\|u-u_h\|_E \,/\, \|u\|_E$ [-]")
    ax = axs[2]
    for el in ("T6", "Q8"):
        h = [r["h"] for r in lam[el]]
        ax.loglog(
            h,
            [r["l2_error_rel"] for r in lam[el]],
            lw=1.4,
            ms=5,
            label=f"{el} curved edges: {lam_rates[el]['rate_l2']:.2f}",
            **STYLE[el],
        )
        ax.loglog(
            h,
            [r["l2_error_rel"] for r in lam_s[el]],
            lw=1.2,
            ms=5,
            color=GREY,
            ls=":",
            marker=STYLE[el]["marker"],
            mfc="white",
            label=f"{el} straight edges: {lam_s_rates[el]['rate_l2']:.2f}",
        )
    ax.set_xlabel(xl)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(r"$\|u-u_h\|_{L_2} \,/\, \|u\|_{L_2}$ [-]")
    ax.set_title("Thick cylinder: L2, curved vs straight edges")
    ax.legend(loc="lower right")
    ax.grid(True, which="both", alpha=0.25)
    fig.suptitle("Convergence on curved domains (fitted rate in the legend)")
    save(fig, "convergence_curved.png")

    lock = {
        "aspect_ratio_cantilever": {
            "description": "2 elements through the depth; tip deflection / exact "
            "(elasticity solution prescribed at the root)",
            "rows": {el: aspect_ratio_study(el, [1, 2, 4, 8]) for el in ("T3", "Q4", "T6", "Q8")},
        },
        "incompressibility_cylinder": {
            "description": "plane-strain Lamé cylinder, 16 x 32 cells, relative error of u_r(a)",
            "rows": {
                el: incompressibility_study(el, [0.3, 0.49, 0.499, 0.4999])
                for el in ("T3", "Q4", "T6", "Q8")
            },
        },
    }
    write_json("locking.json", lock)

    for name, rates in (("cantilever", cant_rates), ("kirsch", kir_rates), ("lame", lam_rates)):
        print(
            name,
            {
                el: {k: round(v, 3) for k, v in r.items() if k.startswith("rate")}
                for el, r in rates.items()
            },
        )


if __name__ == "__main__":
    main()
