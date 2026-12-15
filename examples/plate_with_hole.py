"""Finite plate with a circular hole under uniaxial tension, compared with Kirsch.

Quarter model (symmetry on x = 0 and y = 0), Q8 elements, plane stress, uniform
traction s0 on x = W. Outputs:
  * mesh convergence of Kt at W/a = 20;
  * Kt for W/a = 5, 10, 20, 40 on the 48 x 80 mesh (Kirsch: 3 for W/a -> inf), for the
    square plate and for a strip three times as long as it is wide (loaded
    half-length 3W), which isolates the effect of the short loaded length;
  * docs/images/plate_hole_stress.png (contour, ligament stress, Kt vs W/a).
"""

from __future__ import annotations

import time

import _common  # noqa: F401  (sets the Agg backend before pyplot is imported)
import matplotlib.pyplot as plt
import numpy as np
from _common import save, write_json
from matplotlib.ticker import NullFormatter

from femsolver import problems
from femsolver.analytical import heywood_kt_gross
from femsolver.plotting import BLACK, BLUE, GREY, ORANGE, contour

MESHES = [(12, 20), (24, 40), (48, 80), (96, 160)]  # (n_arc per block, n_radial)
WIDTHS = [5.0, 10.0, 20.0, 40.0]
FINAL = (48, 80)


def kt_of(pr) -> tuple[float, float]:
    s = pr.solution.nodal_stress()
    top = problems.node_at(pr.mesh, (0.0, 1.0))
    side = problems.node_at(pr.mesh, (1.0, 0.0))
    return float(s[top, 0]), float(s[side, 1])


def main() -> None:
    conv = []
    for na, nr in MESHES:
        t0 = time.perf_counter()
        pr = problems.plate_uniform_tension("Q8", na, nr, half_width=20.0)
        kt, syy = kt_of(pr)
        conv.append(
            {
                "n_arc": na,
                "n_radial": nr,
                "n_cells": pr.mesh.n_cells,
                "n_dofs": pr.model.n_dofs,
                "kt": kt,
                "syy_at_a0": syy,
                "seconds": time.perf_counter() - t0,
            }
        )
        print(f"W/a=20 mesh {na}x{nr}: Kt = {kt:.5f}")

    sweep, keep = [], {}
    for W in WIDTHS:
        pr = problems.plate_uniform_tension("Q8", *FINAL, half_width=W)
        kt, syy = kt_of(pr)
        sweep.append(
            {
                "W_over_a": W,
                "kt": kt,
                "syy_at_a0": syy,
                "kt_heywood_long_strip": heywood_kt_gross(1.0 / W),
                "n_dofs": pr.model.n_dofs,
            }
        )
        keep[W] = pr
        print(f"W/a={W:g}: Kt = {kt:.5f}")

    strip = []
    for W in WIDTHS[:3]:
        pr = problems.plate_uniform_tension("Q8", *FINAL, half_width=W, half_length=3 * W)
        kt, syy = kt_of(pr)
        strip.append(
            {
                "W_over_a": W,
                "kt": kt,
                "syy_at_a0": syy,
                "kt_heywood_long_strip": heywood_kt_gross(1.0 / W),
                "n_dofs": pr.model.n_dofs,
            }
        )
        print(f"strip W/a={W:g}: Kt = {kt:.5f}")

    write_json(
        "plate_with_hole.json",
        {
            "problem": "square plate 2W x 2W, central hole radius a, uniform tension s0 along x, "
            "plane stress, quarter model with symmetry, Q8",
            "kt_definition": "nodal-averaged sxx at (0, a) divided by s0",
            "kirsch_infinite_plate": {"kt": 3.0, "syy_at_a0": -1.0},
            "mesh_convergence_W20": conv,
            "width_sweep": sweep,
            "width_sweep_mesh": {
                "n_arc": FINAL[0],
                "n_radial": FINAL[1],
                "note": "elements per block along the arc and radially; two blocks",
            },
            "strip_sweep": strip,
            "strip_sweep_note": "plate 2W wide and 6W long (loaded half-length 3W), same mesh",
            "w20_mesh_difference": {
                "kt_48x80_minus_96x160": conv[2]["kt"] - conv[3]["kt"],
                "kt_24x40_minus_96x160": conv[1]["kt"] - conv[3]["kt"],
            },
        },
    )

    # ------------------------------------------------------------- figure --
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 4.2), constrained_layout=True)
    pr = keep[20.0]
    s = pr.solution.nodal_stress()
    ax = axs[0]
    cs = contour(ax, pr.mesh, s[:, 0], levels=np.linspace(-0.2, 3.0, 17), extend="max")
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 4)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlabel("x / a [-]")
    ax.set_ylabel("y / a [-]")
    ax.set_title(
        rf"$\sigma_{{xx}}/\sigma_0$ near the hole"
        "\n"
        f"(W/a = 20, Q8 48 x 80, {pr.mesh.n_cells:,} cells)",
        fontsize=9,
    )
    cb = fig.colorbar(cs, ax=ax, ticks=np.arange(0, 3.5, 0.5))
    cb.set_label(r"$\sigma_{xx}/\sigma_0$ [-]", fontsize=9)
    ax.annotate(
        rf"$K_t$ = {kt_of(pr)[0]:.3f}",
        xy=(0.0, 1.0),
        xytext=(0.6, 1.9),
        arrowprops=dict(arrowstyle="->", color="white"),
        color="white",
        fontsize=9,
    )

    ax = axs[1]
    y = np.linspace(1.0, 8.0, 300)
    kir = keep[20.0].exact.stress(np.column_stack([np.zeros_like(y), y]))[:, 0]
    for W, col, mk in ((20.0, BLUE, "o"), (5.0, ORANGE, "s")):
        p = keep[W]
        idx = p.mesh.nodes_where(lambda x: np.isclose(x[:, 0], 0.0) & (x[:, 1] <= 8.0))
        idx = idx[np.argsort(p.mesh.nodes[idx, 1])][::4]
        ax.plot(
            p.mesh.nodes[idx, 1],
            p.solution.nodal_stress()[idx, 0],
            ls="none",
            marker=mk,
            ms=4,
            mfc="white",
            mew=1.2,
            color=col,
            label=f"FE nodes, W/a = {W:g}",
        )
    ax.plot(y, kir, color=BLACK, lw=1.2, label="Kirsch (infinite plate)", zorder=5)
    ax.set_xlim(0.8, 8.2)
    ax.set_xlabel("y / a along x = 0 [-]")
    ax.set_ylabel(r"$\sigma_{xx}/\sigma_0$ [-]")
    ax.set_title("Stress along the net section (x = 0)")
    ax.legend()

    ax = axs[2]
    Ws = np.array([r["W_over_a"] for r in sweep])
    ax.semilogx(Ws, [r["kt"] for r in sweep], "o-", color=BLUE, label="FE, square plate")
    ax.semilogx(
        [r["W_over_a"] for r in strip],
        [r["kt"] for r in strip],
        "s-",
        color=ORANGE,
        mfc="white",
        label="FE, strip 3x as long as wide",
    )
    wfine = np.geomspace(4.0, 50.0, 100)
    ax.semilogx(
        wfine,
        [heywood_kt_gross(1 / w) for w in wfine],
        "--",
        color=GREY,
        label="Heywood fit, long strip of width 2W",
    )
    ax.axhline(3.0, color=BLACK, lw=1.0, label="Kirsch, infinite plate")
    for r in sweep:
        ax.annotate(
            f"{r['kt']:.3f}",
            (r["W_over_a"], r["kt"]),
            textcoords="offset points",
            xytext=(4, 6),
            fontsize=9,
            color=BLUE,
        )
    ax.set_xticks(Ws)
    ax.set_xticklabels([f"{w:g}" for w in Ws])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(2.97, 3.64)
    ax.set_xlim(3.5, 60)
    ax.set_xlabel("plate half-width / hole radius, W/a [-]")
    ax.set_ylabel(r"$K_t = \sigma_{xx}(0, a)/\sigma_0$ [-]")
    ax.set_title("Stress concentration vs plate size")
    ax.legend(loc="upper right")
    fig.suptitle(
        "Plate with a circular hole under uniaxial tension: Q8 48 x 80 finite elements vs Kirsch"
    )
    save(fig, "plate_hole_stress.png")


if __name__ == "__main__":
    main()
