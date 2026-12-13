"""Mesh-convergence study for T3, Q4, T6 and Q8.

Problems with exact solutions:
  * plane-stress cantilever (Timoshenko & Goodier), rectangular domain;
  * plate with a hole loaded by Kirsch tractions, curved boundary + stress raiser;
  * plane-strain thick cylinder (Lame), curved boundaries.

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
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from _common import save, write_json

from femsolver.convergence import (
    THEORETICAL,
    cantilever_study,
    fit_rate,
    full_clamp_study,
    kirsch_study,
    lame_study,
)
from femsolver.plotting import BLUE, ORANGE

ELEMENTS = ["T3", "Q4", "T6", "Q8"]
STYLE = {
    "T3": dict(color=BLUE, ls="--", marker="^", mfc="white"),
    "Q4": dict(color=BLUE, ls="-", marker="s"),
    "T6": dict(color=ORANGE, ls="--", marker="^", mfc="white"),
    "Q8": dict(color=ORANGE, ls="-", marker="s"),
}
CANTILEVER_MESHES = {"T3": [2, 4, 8, 16, 32, 64], "Q4": [2, 4, 8, 16, 32, 64],
                     "T6": [1, 2, 4, 8, 16, 32], "Q8": [1, 2, 4, 8, 16, 32]}
CURVED_MESHES = [2, 4, 8, 16, 32]
FULL_CLAMP_MESHES = [4, 8, 16, 32, 64]  # ny; ny = 4 is the validation-table mesh
N_FIT = 3  # rates are fitted on the three finest meshes


def summarise(rows: dict[str, list[dict]], keys: tuple[str, ...]) -> dict:
    out = {}
    for el, rr in rows.items():
        h = np.array([r["h"] for r in rr])
        out[el] = {
            f"rate_{k}": fit_rate(h[-N_FIT:], [r[f"{k}_error_rel"] for r in rr][-N_FIT:]) for k in keys
        }
        out[el]["theory"] = dict(zip(("energy", "l2"), THEORETICAL[el]))
    return out


def panel(ax, rows, key, rates, title, xlabel="element size h / D [-]"):
    for el in ELEMENTS:
        h = [r["h"] for r in rows[el]]
        e = [r[f"{key}_error_rel"] for r in rows[el]]
        p = THEORETICAL[el][0 if key == "energy" else 1]
        ax.loglog(h, e, label=f"{el}: fitted {rates[el][f'rate_{key}']:.2f} (theory {p})",
                  lw=1.4, ms=5, **STYLE[el])
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(True, which="both", alpha=0.25)


def main() -> None:
    cant = {el: cantilever_study(el, CANTILEVER_MESHES[el]) for el in ELEMENTS}
    cant_rates = summarise(cant, ("energy", "l2"))
    write_json("convergence_cantilever.json", {
        "problem": "plane-stress cantilever, L/D = 8, parabolic end shear, exact displacements on x = 0",
        "h_definition": "element side D / ny (square elements; triangles are split squares)",
        "rate_fit": f"least squares on the {N_FIT} finest meshes",
        "rates": cant_rates, "rows": cant,
    })

    clamp = {el: full_clamp_study(el, FULL_CLAMP_MESHES) for el in ("Q8", "T6")}
    write_json("cantilever_full_clamp.json", {
        "problem": "plane-stress cantilever, L/D = 8, parabolic end shear, every node on x = 0 fixed",
        "relative_difference": "(tip deflection Timoshenko-Goodier - FE) / Timoshenko-Goodier",
        "rows": clamp,
    })
    for el, rr in clamp.items():
        print(f"full clamp {el}:", [f"{r['relative_difference']:.3e}" for r in rr])

    kir = {el: kirsch_study(el, CURVED_MESHES) for el in ELEMENTS}
    lam = {el: lame_study(el, CURVED_MESHES) for el in ELEMENTS}
    kir_rates = summarise(kir, ("energy", "l2"))
    lam_rates = summarise(lam, ("energy", "l2"))
    write_json("convergence_kirsch.json", {
        "problem": "quarter plate [0,5a]^2 with hole radius a, Kirsch tractions on outer edges",
        "h_definition": "largest corner-to-corner element edge in the mesh",
        "rate_fit": f"least squares on the {N_FIT} finest meshes",
        "rates": kir_rates, "rows": kir,
    })
    write_json("convergence_lame.json", {
        "problem": "plane-strain thick cylinder a = 1, b = 2, internal pressure, quarter model",
        "h_definition": "largest corner-to-corner element edge in the mesh",
        "rate_fit": f"least squares on the {N_FIT} finest meshes",
        "rates": lam_rates, "rows": lam,
    })

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    panel(axs[0], cant, "energy", cant_rates, "Cantilever: relative energy-norm error")
    panel(axs[1], cant, "l2", cant_rates, "Cantilever: relative L2 displacement error")
    axs[0].set_ylabel(r"$\|u-u_h\|_E \,/\, \|u\|_E$ [-]")
    axs[1].set_ylabel(r"$\|u-u_h\|_{L_2} \,/\, \|u\|_{L_2}$ [-]")
    fig.suptitle("Mesh convergence, plane-stress cantilever vs Timoshenko-Goodier (L/D = 8)")
    save(fig, "convergence_cantilever.png")

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    panel(axs[0], kir, "energy", kir_rates, "Plate with hole (Kirsch tractions)",
          "largest element edge h / a [-]")
    panel(axs[1], lam, "energy", lam_rates, "Thick cylinder, plane strain (Lame)",
          "largest element edge h / a [-]")
    for ax in axs:
        ax.set_ylabel(r"$\|u-u_h\|_E \,/\, \|u\|_E$ [-]")
    fig.suptitle("Energy-norm convergence on curved domains (isoparametric T6/Q8 edges)")
    save(fig, "convergence_curved.png")

    for name, rates in (("cantilever", cant_rates), ("kirsch", kir_rates), ("lame", lam_rates)):
        print(name, {el: {k: round(v, 3) for k, v in r.items() if k.startswith("rate")}
                     for el, r in rates.items()})


if __name__ == "__main__":
    main()
