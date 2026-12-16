"""Every rounded number quoted in README.md matches results/*.json.

Each claim is the README fragment rebuilt from the committed JSON, rounded half up from the
stored value, so a rerun that changes a result, or a hand edit of the README, shows up here.
"""

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
ELEMENTS = ("T3", "Q4", "T6", "Q8")


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def _dec(x: float) -> Decimal:
    return Decimal(repr(float(x)))


def fixed(x: float, decimals: int) -> str:
    """``x`` rounded half up to ``decimals`` decimal places."""
    return str(_dec(x).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


def sci(x: float, digits: int = 2) -> str:
    """``x`` rounded half up to ``digits`` significant digits, written as in the README: 8.1e-3."""
    d = _dec(x)
    exp = d.adjusted()
    mant = d.scaleb(-exp).quantize(Decimal(1).scaleb(1 - digits), rounding=ROUND_HALF_UP)
    if abs(mant) >= 10:  # 9.96 -> 10.0: renormalise
        exp += 1
        mant = d.scaleb(-exp).quantize(Decimal(1).scaleb(1 - digits), rounding=ROUND_HALF_UP)
    return f"{mant}e{exp}"


def pct(x: float, decimals: int) -> str:
    """100 x, rounded half up to ``decimals`` decimal places."""
    return str((_dec(x) * 100).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


def tol(x: float) -> str:
    """A tolerance as written in the tables: 1e-9, 1.5e-7."""
    d = _dec(x)
    exp = d.adjusted()
    return f"{d.scaleb(-exp).normalize()}e{exp}"


def slash(values) -> str:
    return " / ".join(values)


def checks() -> list[dict]:
    return load("validation")["checks"]


def worst(prefixes: tuple[str, ...], quantity: str = "") -> dict:
    """The check with the largest error among cases starting with one of ``prefixes``."""
    rows = [c for c in checks() if c["case"].startswith(prefixes) and quantity in c["quantity"]]
    assert rows, prefixes
    return max(rows, key=lambda c: c["error"])


def check(case_prefix: str, quantity: str) -> dict:
    (c,) = [c for c in checks() if c["case"].startswith(case_prefix) and quantity in c["quantity"]]
    return c


def rates_row(label: str, rates: dict, elements=ELEMENTS) -> str:
    cells = []
    for key in ("rate_energy", "rate_l2"):
        cells.append(slash(fixed(rates[e][key], 2) if e in elements else "-" for e in ELEMENTS))
    return f"| {label} | {cells[0]} | {cells[1]} |"


def claims() -> list[str]:
    """The README fragments, rebuilt from results/."""
    v = load("validation")
    cant, lame, kir = (load(f"convergence_{n}") for n in ("cantilever", "lame", "kirsch"))
    lock, plate, clamp = load("locking"), load("plate_with_hole"), load("cantilever_full_clamp")
    out = []

    # Lede and headline table
    n_ref = sum("(reference:" in c["case"] for c in v["checks"])
    n_pass = sum(c["passed"] for c in v["checks"])
    out.append(f"All {v['n_checks']} closed-form checks are inside their tolerances")
    out.append(
        f"| {n_pass} / {v['n_checks']} ({v['n_checks'] - n_ref} against the exact solution of the "
        f"modelled problem, {n_ref} against a related idealisation) |"
    )
    k_last = [kir["rates"][e]["step_rates_energy"][-1] for e in ELEMENTS]
    assert fixed(k_last[2], 2) == fixed(k_last[3], 2)
    out.append(
        f"step rates at the finest mesh are {fixed(k_last[0], 2)} to {fixed(k_last[1], 2)} and "
        f"{fixed(k_last[2], 2)}"
    )
    exact_cases = ("Pratt", "Tripod", "Three-bar", "Cantilever", "Simply", "Fixed", "Propped")
    exact = worst((*exact_cases, "Patch"))
    assert exact["case"].startswith("Cantilever inclined")
    out.append(f"| error <= {sci(exact['error'])} (relative for beams;")
    out.append(f"The largest observed error is {sci(exact['error'])} (inclined cantilever;")
    cr = cant["rates"]
    out.append(f"| {slash(fixed(cr[e]['rate_energy'], 3) for e in ELEMENTS)} |")
    out.append(
        f"| {slash(fixed(cr[e]['rate_l2'], 3) for e in ELEMENTS)} "
        f"(T6: {fixed(cr['T6']['step_rates_l2'][-1], 2)} at the finest step"
    )
    w40 = next(r for r in plate["width_sweep"] if r["W_over_a"] == 40)
    out.append(f"(Kirsch: 3) | {fixed(w40['kt'], 3)} |")

    # What the numbers say
    portal = worst(("Portal",))
    out.append(f"slope-deflection solution to {sci(portal['error'])}, the limit")
    out.append(rates_row("Cantilever (plane stress)", cr))
    out.append(rates_row("Lamé cylinder (plane strain)", lame["rates"]))
    out.append(rates_row("Plate with a hole, Kirsch tractions", kir["rates"]))
    for label, data in (("Lamé cylinder", lame), ("Plate with a hole", kir)):
        out.append(
            rates_row(
                f"{label}, T6 / Q8 with mid-side nodes on the chords",
                data["straight_sided_control"]["rates"],
                ("T6", "Q8"),
            )
        )
    t6 = next(r for r in cant["rows"]["T6"] if r["n_dofs"] == 66690)
    t3 = next(r for r in cant["rows"]["T3"] if r["n_dofs"] == 66690)
    assert fixed(t3["energy_error_rel"] / t6["energy_error_rel"], -2) == "4E+2"  # "about 400"
    out.append(
        f"At the same {t6['n_dofs']:,} degrees of freedom (dofs) the cantilever's T6 energy error "
        f"is {sci(t6['energy_error_rel'])} against {sci(t3['energy_error_rel'])} for T3"
    )
    assert [r["n"] for r in kir["rows"]["T3"][-2:]] == [32, 64]
    out.append(
        "(n = 32 to 64) are "
        + ", ".join(f"{fixed(x, 2)} ({e})" for x, e in zip(k_last[:3], ELEMENTS[:3]))
        + f" and {fixed(k_last[3], 2)} (Q8)"
    )
    t6r = cant["rows"]["T6"]
    steps = cant["rates"]["T6"]["step_rates_l2"]
    assert [r["ny"] for r in t6r[2:]] == [4, 8, 16, 32, 64]
    out.append(
        "ny = 4 to 8, 8 to 16, 16 to 32 and 32 to 64 are "
        f"{fixed(steps[2], 2)}, {fixed(steps[3], 2)}, {fixed(steps[4], 2)} and {fixed(steps[5], 2)}"
    )
    out.append(f"The finest relative L2 error is {sci(t6r[-1]['l2_error_rel'])}")
    curved = {e: lame["rows"][e][-1]["energy_error_rel"] for e in ("T6", "Q8")}
    chord = {e: lame["straight_sided_control"]["rows"][e][-1]["energy_error_rel"] for e in curved}
    out.append(
        f"T6 {sci(chord['T6'])} against {sci(curved['T6'])}, "
        f"Q8 {sci(chord['Q8'])} against {sci(curved['Q8'])}."
    )
    q4 = check("Plane-stress cantilever vs", "Q4 tip")
    t3c = check("Plane-stress cantilever vs", "T3 tip")
    assert q4["mesh"] == "Q4 64 x 8" and t3c["mesh"] == "T3 128 x 16"
    out.append(f"Q4 on 64 x 8 is {pct(q4['error'], 2)}% off the Timoshenko-Goodier tip deflection")
    out.append(f"T3 on 128 x 16 is {pct(t3c['error'], 1)}% off")
    added = load("locking_qm6_q9")
    ar = lock["aspect_ratio_cantilever"]["rows"] | added["aspect_ratio_cantilever"]["rows"]
    nu = lock["incompressibility_cylinder"]["rows"] | added["incompressibility_cylinder"]["rows"]
    for e in ELEMENTS + ("QM6", "Q9"):
        assert [r["aspect_ratio"] for r in ar[e]] == [1, 2, 4, 8]
        assert [(r["nu"], r["n_r"], r["n_theta"]) for r in nu[e]] == [
            (x, 16, 32) for x in (0.3, 0.49, 0.499, 0.4999)
        ]
        tips = slash(fixed(r["tip_over_exact"], 3) for r in ar[e])
        errs = slash(
            fixed(x, 2) if x >= 0.1 else sci(x) for x in (r["u_r_a_rel_error"] for r in nu[e])
        )
        out.append(f"| {e} | {tips} | {errs} |")
    mesh = plate["width_sweep_mesh"]
    out.append(
        f"Q8 mesh ({mesh['n_arc']} x {mesh['n_radial']} elements per block, "
        f"{2 * mesh['n_arc'] * mesh['n_radial']:,} cells, {w40['n_dofs']:,} dofs)"
    )
    widths, strips = plate["width_sweep"], plate["strip_sweep"]
    assert [r["W_over_a"] for r in widths] == [5, 10, 20, 40]
    assert [r["W_over_a"] for r in strips] == [5, 10, 20]
    out.append("| Square plate | " + " | ".join(fixed(r["kt"], 3) for r in widths) + " |")
    out.append(" | ".join(fixed(r["kt"], 3) for r in strips) + " | not run |")
    out.append(
        "| Heywood's long-strip fit | "
        + " | ".join(fixed(r["kt_heywood_long_strip"], 3) for r in widths)
        + " |"
    )
    conv = plate["mesh_convergence_W20"]
    out.append(
        f"refining from {conv[0]['n_dofs']:,} to {conv[-1]['n_dofs']:,} dofs moves Kt from "
        f"{fixed(conv[0]['kt'], 4)} to {fixed(conv[-1]['kt'], 4)}, and the 48 x 80 value is "
        f"{sci(plate['w20_mesh_difference']['kt_48x80_minus_96x160'])} above the finest one"
    )
    gaps = [r["kt"] / r["kt_heywood_long_strip"] - 1 for r in strips]
    assert gaps[0] > gaps[1] > gaps[2] > 0  # "closer at 10 and 20"
    out.append(f"the long strip is {pct(gaps[0], 1)}% above the fit at W/a = 5")
    q8_32 = next(r for r in kir["rows"]["Q8"] if r["n"] == 32)
    out.append(f"Q8 gives Kt = {fixed(q8_32['kt'], 4)} at n = 32")
    hoop, radial = check("Thick cylinder", "hoop"), check("Thick cylinder", "radial")
    u_r = [c["error"] for c in checks() if c["quantity"].startswith("u_r at")]
    assert max(u_r) < 2e-7  # "within 2e-7"
    out.append(
        f"hoop stress is off by {pct(hoop['error'], 1)}% and the radial stress by "
        f"{pct(radial['error'], 1)}%"
    )

    # Verification table and its notes
    def row(c_list) -> str:
        return (
            " | "
            + ", ".join(sci(c["error"]) for c in c_list)
            + " | "
            + ", ".join(tol(c["tolerance"]) for c in c_list)
            + " |"
        )

    out.append(row([worst(("Pratt", "Tripod"))]).replace(" | 1e-9 |", " | 1e-9, 1e-12 |"))
    assert {c["tolerance"] for c in checks() if c["case"].startswith(("Pratt", "Tripod"))} == {
        1e-9,
        1e-12,
    }
    out.append(row([worst(("Three-bar",))]))
    out.append(row([worst(("Cantilever,", "Simply", "Fixed", "Propped", "Cantilever inclined"))]))
    out.append(row([portal]))
    out.append(row([worst(("Patch",))]))
    tg = [check("Plane-stress cantilever vs", f"{e} tip") for e in ("Q8", "T6", "Q4", "T3")]
    out.append(
        f"| {slash(sci(c['error']) for c in tg)} | {slash(tol(c['tolerance']) for c in tg)} |"
    )
    out.append(row([check("Plane-stress cantilever, fully clamped", "Q8")]))
    w20 = [check("Plate with hole, W/a = 20", q) for q in ("Kt", "syy")]
    out.append(row(w20))
    out.append(row([check("Plate with hole, Kirsch", "Kt")]))
    lame_u = [check("Thick cylinder", f"u_r at r = {p}") for p in ("a", "b")]
    out.append(" | " + ", ".join(sci(c["error"]) for c in lame_u) + " | 1e-6 |")
    out.append(row([hoop, radial]))
    out.append(f"The reference tip deflection {fixed(tg[0]['reference'], 4)} is")
    q8c = clamp["rows"]["Q8"]
    assert (q8c[0]["nx"], q8c[0]["ny"], q8c[-1]["nx"], q8c[-1]["ny"]) == (32, 4, 512, 64)
    out.append(
        f"the tip is {pct(q8c[0]['relative_difference'], 2)}% below it on the 32 x 4 mesh and "
        f"{pct(q8c[-1]['relative_difference'], 3)}% below on 512 x 64"
    )
    syy_diff = conv[1]["syy_at_a0"] - conv[-1]["syy_at_a0"]
    assert syy_diff < 0  # "below"
    out.append(
        f"its Kt is {sci(plate['w20_mesh_difference']['kt_24x40_minus_96x160'])} above the "
        f"mesh-converged FE value ({fixed(conv[-1]['kt'], 5)} on 96 x 160 per block) and its syy "
        f"is {sci(-syy_diff)} below the mesh-converged one"
    )
    out.append(f"most of the {sci(w20[0]['error'])} deviation from 3")
    return out


@pytest.mark.parametrize("fragment", claims(), ids=lambda f: f[:60])
def test_readme_quotes_results(fragment):
    assert fragment in README


ALL_ELEMENTS = ("T3", "Q4", "QM6", "T6", "Q8", "Q9")


def elements_doc_claims() -> list[str]:
    """Numbers quoted in docs/elements.md and the README summary of it."""
    d = load("distorted_mesh")
    rect, trap = d["rectangles"], d["trapezoids"]
    out = []
    for e in ALL_ELEMENTS:
        r32 = {
            k: next(r for r in d[k][e]["rows"] if r["ny"] == 32)
            for k in ("rectangles", "trapezoids")
        }
        out.append(
            f"| {e} | {fixed(rect[e]['rate_energy'], 2)} / {fixed(trap[e]['rate_energy'], 2)} "
            f"| {fixed(rect[e]['rate_l2'], 2)} / {fixed(trap[e]['rate_l2'], 2)} "
            f"| {sci(r32['rectangles']['energy_error_rel'])} / {sci(r32['trapezoids']['energy_error_rel'])} |"
        )
    steps = [fixed(x, 2) for x in trap["Q8"]["step_rates_energy"]]
    out.append(f"{', '.join(steps[:-1])} and {steps[-1]}")
    q8, q9 = (next(r for r in trap[e]["rows"] if r["ny"] == 32) for e in ("Q8", "Q9"))
    out.append(f"{fixed(q8['energy_error_rel'] / q9['energy_error_rel'], 0)} times")
    out.append(
        f"energy rate {fixed(trap['Q8']['rate_energy'], 2)} against {fixed(trap['Q9']['rate_energy'], 2)} for Q9"
    )
    lock, added = load("locking"), load("locking_qm6_q9")
    ar = {
        e: src["aspect_ratio_cantilever"]["rows"][e][-1]["tip_over_exact"]
        for src, e in ((lock, "Q4"), (added, "QM6"))
    }
    nu = {
        e: src["incompressibility_cylinder"]["rows"][e][-1]["u_r_a_rel_error"]
        for src, e in ((lock, "Q4"), (added, "QM6"))
    }
    out.append(
        f"tip deflection is {fixed(ar['QM6'], 3)} of the exact one where Q4 gives {fixed(ar['Q4'], 3)}"
    )
    out.append(f"u_r(a) is {sci(nu['QM6'])} where Q4's is {fixed(nu['Q4'], 2)}")
    return out


@pytest.mark.parametrize("fragment", elements_doc_claims(), ids=lambda f: f[:60])
def test_elements_doc_quotes_results(fragment):
    assert fragment in (ROOT / "docs" / "elements.md").read_text()


def test_readme_summarises_the_trapezoid_result():
    trap = load("distorted_mesh")["trapezoids"]
    assert (
        f"energy rate {fixed(trap['Q8']['rate_energy'], 2)} against "
        f"{fixed(trap['Q9']['rate_energy'], 2)} for Q9"
    ) in README


FINEST = ("cantilever_rectangles", "cantilever_trapezoids", "kirsch")


def recovery_doc_claims() -> list[str]:
    """Numbers quoted in docs/recovery.md."""
    d = load("error_estimator")
    out = []
    for e in ALL_ELEMENTS:
        cells = [
            f"{fixed(d[k][e][-1]['effectivity'], 3)} ({fixed(d[k][e][-1]['recovered_over_fe_error'], 3)})"
            for k in FINEST
        ]
        out.append(f"| {e} | {' | '.join(cells)} |")
    for r in d["lame_inner_wall"]["rows"]:
        out.append(
            f"| {r['element']} | {sci(r['hoop_error_rel_extrapolated'])} / {sci(r['hoop_error_rel_spr'])} "
            f"| {sci(r['radial_error_rel_extrapolated'])} / {sci(r['radial_error_rel_spr'])} |"
        )
    q8 = d["kirsch"]["Q8"][0]
    out.append(f"n = {q8['n']}) Q8 overestimates the error by {pct(q8['effectivity'] - 1, 0)}%")
    return out


def readme_recovery_claim(d: dict) -> str:
    worst_eff = max(abs(d[k][e][-1]["effectivity"] - 1) for k in FINEST for e in ALL_ELEMENTS)
    return f"within {pct(worst_eff, 1)}% of the true energy-norm error"


@pytest.mark.parametrize("fragment", recovery_doc_claims(), ids=lambda f: f[:60])
def test_recovery_doc_quotes_results(fragment):
    assert fragment in (ROOT / "docs" / "recovery.md").read_text()


def test_readme_summarises_the_recovery_results():
    d = load("error_estimator")
    q8 = next(r for r in d["lame_inner_wall"]["rows"] if r["element"] == "Q8")
    assert readme_recovery_claim(d) in README
    assert (
        f"cuts the two errors to {sci(q8['hoop_error_rel_spr'])} and {sci(q8['radial_error_rel_spr'])}"
    ) in README


def dolfinx_claims() -> tuple[list[str], list[str]]:
    """(fragments of docs/verification.md, fragments of README.md) from the DOLFINx cross-check."""
    rows = load("dolfinx_crosscheck")["rows"]
    worst = max(max(r["compliance_rel_diff"], r["displacement_rel_diff"]) for r in rows)
    doc = [
        f"| {r['problem']}, {r['mesh']} | {r['element']} ({r['dolfinx_element']}) | "
        f"{r['n_dofs_dolfinx']} | {sci(r['compliance_rel_diff'])} / {sci(r['displacement_rel_diff'])} |"
        for r in rows
    ]
    doc.append(f"The largest difference is {sci(worst)}")
    q8 = next(r for r in rows if r["element"] == "Q8" and r["mesh"].startswith("trapezoids"))
    readme = [
        f"| relative difference <= {sci(worst)} |",
        f"to {sci(max(q8['compliance_rel_diff'], q8['displacement_rel_diff']))}",
        f"({len(rows)} cases:",
    ]
    return doc, readme


@pytest.mark.parametrize("fragment", dolfinx_claims()[0], ids=lambda f: f[:60])
def test_verification_doc_quotes_the_dolfinx_results(fragment):
    assert fragment in (ROOT / "docs" / "verification.md").read_text()


@pytest.mark.parametrize("fragment", dolfinx_claims()[1], ids=lambda f: f[:60])
def test_readme_quotes_the_dolfinx_results(fragment):
    assert fragment in README
