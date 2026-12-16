"""The committed DOLFINx cross-check, against a fresh femsolver solve on this machine."""

import json
from pathlib import Path

import pytest

from femsolver import problems

D = json.loads(
    (Path(__file__).resolve().parents[1] / "results" / "dolfinx_crosscheck.json").read_text()
)


def femsolver_side(row: dict) -> tuple[float, float, int]:
    if row["problem"].startswith("cantilever"):
        offset = 0.25 if row["mesh"].startswith("trapezoids") else 0.0
        pr = problems.cantilever(row["element"], 4, clamp="full", trapezoid_offset=offset)
        node, comp = problems.node_at(pr.mesh, (pr.exact.L, 0.5 * pr.exact.D)), 1
    else:
        pr = problems.thick_cylinder("T6", 8, 16)
        node, comp = problems.node_at(pr.mesh, (pr.exact.a, 0.0)), 0
    sol = pr.solution
    return float(sol.load @ sol.u_flat), float(sol.displacement[node, comp]), pr.model.n_dofs


def test_every_case_agrees_to_round_off():
    assert len(D["rows"]) == 11
    for r in D["rows"]:
        assert r["n_dofs_femsolver"] == r["n_dofs_dolfinx"]
        assert r["compliance_rel_diff"] < 1e-10, (r["mesh"], r["element"])
        assert r["displacement_rel_diff"] < 1e-10, (r["mesh"], r["element"])


@pytest.mark.parametrize("i", range(len(D["rows"])))
def test_fresh_femsolver_solve_matches_dolfinx(i):
    r = D["rows"][i]
    compliance, disp, n_dofs = femsolver_side(r)
    assert n_dofs == r["n_dofs_dolfinx"]
    assert compliance == pytest.approx(r["compliance_dolfinx"], rel=1e-9)
    assert disp == pytest.approx(r["displacement_dolfinx"], rel=1e-9)
