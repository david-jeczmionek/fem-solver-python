"""Deformed shapes: Pratt truss, portal frame and a plane-stress cantilever.

Writes results/structures.json and docs/images/deformed_shapes.png.
"""

from __future__ import annotations

import _common  # noqa: F401  (sets the Agg backend before pyplot is imported)
import matplotlib.pyplot as plt
import numpy as np
from _common import save, write_json
from matplotlib.lines import Line2D

import femsolver as fs
from femsolver import problems
from femsolver.plotting import BLACK, BLUE, GREY, ORANGE, contour, plot_mesh


def portal():
    """Fixed-base steel portal (IPE 300 everywhere), wind at eaves + roof load."""
    h, L, n = 4.0, 6.0, 8
    E, A, I = 210e9, 53.8e-4, 8356e-8
    corners = np.array([[0, 0], [0, h], [L, h], [L, 0]], float)
    pts, members, groups = [corners[0]], [], []
    for k in range(3):
        start = len(pts) - 1
        for i in range(1, n + 1):
            pts.append(corners[k] + (corners[k + 1] - corners[k]) * i / n)
            members.append([start + i - 1, start + i])
            groups.append(k)
    nodes = np.array(pts)
    frame = fs.Frame2D(nodes, np.array(members), E, A, I)
    top_left, base_right = n, 3 * n
    w, H = 15e3, 20e3
    loads = [
        fs.DistributedLoad(e, (0.0, -w), axes="global") for e, g in enumerate(groups) if g == 1
    ]
    res = frame.solve(
        {top_left: (H, 0.0, 0.0)}, {0: (True, True, True), base_right: (True, True, True)}, loads
    )
    beam_M = np.concatenate(
        [res.internal_forces(e, 21)["M"] for e, g in enumerate(groups) if g == 1]
    )
    info = {
        "geometry": {
            "height_m": h,
            "span_m": L,
            "elements_per_member": n,
            "section": "IPE 300: A = 53.8 cm^2, I = 8356 cm^4",
            "E_Pa": E,
        },
        "loads": {"horizontal_at_left_eave_N": H, "roof_udl_N_per_m": w},
        "eave_sway_mm": 1e3 * float(res.displacement[top_left, 0]),
        "midspan_deflection_mm": 1e3 * float(res.displacement[n + n // 2, 1]),
        "base_moment_left_Nm": float(res.reactions[0, 2]),
        "base_moment_right_Nm": float(res.reactions[base_right, 2]),
        "max_sagging_beam_moment_Nm": float(beam_M.max()),
        "max_hogging_beam_moment_Nm": float(beam_M.min()),
        "sum_reactions_N": res.reactions[:, :2].sum(axis=0).tolist(),
    }
    return frame, res, info


def main() -> None:
    truss, tres = problems.pratt_truss()
    frame, fres, finfo = portal()
    cant = problems.cantilever("Q8", 4)
    cu = cant.solution.displacement
    tip = problems.node_at(cant.mesh, (cant.exact.L, 0.0))

    write_json(
        "structures.json",
        {
            "pratt_truss": {
                "panel_m": problems.PRATT_PANEL,
                "height_m": problems.PRATT_HEIGHT,
                "load_per_inner_joint_N": problems.PRATT_LOAD,
                "section": {"E_Pa": float(truss.E[0]), "A_m2": float(truss.A[0])},
                "member_forces_N": tres.axial_force.tolist(),
                "midspan_deflection_mm": 1e3 * float(tres.displacement[2, 1]),
            },
            "portal_frame": finfo,
            "plane_stress_cantilever_Q8_32x4": {
                "tip_deflection": float(cu[tip, 1]),
                "tip_deflection_exact": cant.exact.tip_deflection(),
                "max_von_mises_nodal": float(cant.solution.von_mises_nodal().max()),
            },
        },
    )

    fig = plt.figure(figsize=(11, 7.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.62])
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]

    ax = axs[0]
    scale = 150.0
    X, U = truss.nodes, tres.displacement
    for (i, j), N in zip(truss.members, tres.axial_force):
        ax.plot(*X[[i, j]].T, color=GREY, lw=1.0, ls=":")
        col = BLUE if N > 1e-6 else (ORANGE if N < -1e-6 else BLACK)
        ax.plot(*(X[[i, j]] + scale * U[[i, j]]).T, color=col, lw=2.2)
        mid = X[[i, j]].mean(axis=0) + scale * U[[i, j]].mean(axis=0)
        label = "0" if abs(N) < 1e-6 else f"{N / 1e3:+.2f}"
        ax.text(
            *mid,
            label,
            fontsize=9,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
        )
    for k in (1, 2, 3):
        p0 = X[k] + scale * U[k]
        ax.annotate("", xy=p0 - [0, 0.9], xytext=p0, arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.legend(
        handles=[
            Line2D([], [], color=BLUE, lw=2.2, label="tension"),
            Line2D([], [], color=ORANGE, lw=2.2, label="compression"),
            Line2D([], [], color=BLACK, lw=2.2, label="zero force"),
            Line2D([], [], color=GREY, ls=":", label="undeformed"),
        ],
        loc="upper center",
        ncol=4,
        fontsize=8.5,
    )
    ax.set_aspect("equal")
    ax.set_ylim(-1.2, 5.2)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"Pratt truss, 3 x 10 kN: member forces [kN],\ndisplacements x{scale:g}")

    ax = axs[1]
    scale = 100.0
    for e in range(len(frame.members)):
        ax.plot(*frame.nodes[frame.members[e]].T, color=GREY, lw=1.0, ls=":")
        ax.plot(*frame.deflected_shape(fres, e, 11, scale).T, color=ORANGE, lw=2.0)
    ax.annotate(
        "20 kN",
        xy=(0, 4.0),
        xytext=(-1.6, 4.0),
        va="center",
        arrowprops=dict(arrowstyle="->", color=BLACK),
    )
    ax.text(3.0, 4.65, "15 kN/m", ha="center", va="bottom")
    for xq in np.linspace(0.3, 5.7, 7):
        ax.annotate("", xy=(xq, 4.05), xytext=(xq, 4.6), arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.plot([-0.4, 0.4], [0, 0], color=BLACK, lw=3)
    ax.plot([5.6, 6.4], [0, 0], color=BLACK, lw=3)
    ax.set_aspect("equal")
    ax.set_xlim(-2.0, 7.0)
    ax.set_ylim(-0.6, 5.4)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(
        f"Fixed-base portal frame, deflected shape x{scale:g}\n"
        f"eave sway {finfo['eave_sway_mm']:.1f} mm"
    )

    ax = axs[2]
    scale = 0.5
    deformed = cant.mesh.nodes + scale * cu
    cs = contour(ax, cant.mesh, cant.solution.von_mises_nodal(), nodes=deformed)
    plot_mesh(ax, cant.mesh, nodes=deformed, colors="white", linewidths=0.4)
    plot_mesh(ax, cant.mesh, colors=GREY, linewidths=0.3, linestyles=":")
    ax.set_aspect("equal")
    ax.set_xlabel("x / D [-]")
    ax.set_ylabel("y / D [-]")
    ax.set_title(
        "Plane-stress cantilever (Q8, 32 x 4), tip load P in +y, exact displacements "
        "prescribed at the root:\n"
        f"von Mises on the deformed mesh (displacements x{scale:g}), "
        "L = 8, D = 1, E = 1000, tip deflection "
        f"{cu[tip, 1]:.4f} (exact {cant.exact.tip_deflection():.4f})"
    )
    cb = fig.colorbar(cs, ax=ax, orientation="horizontal", shrink=0.7, pad=0.02, aspect=40)
    cb.set_label(r"von Mises stress $\sigma_{vM}$ / (P / D) [-]")
    fig.suptitle("Deformed shapes")
    save(fig, "deformed_shapes.png")


if __name__ == "__main__":
    main()
