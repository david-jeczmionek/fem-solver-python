"""Run every analytical benchmark and write results/validation.json and a Markdown table."""

from __future__ import annotations

import time

from _common import RESULTS, ROOT, write_json

from femsolver import benchmarks


def _fmt_tol(t: float) -> str:
    """One significant digit when that is exact (1e-10), two otherwise (1.5e-02)."""
    short = f"{t:.0e}"
    return short if float(short) == t else f"{t:.1e}"


def main() -> None:
    t0 = time.perf_counter()
    checks = benchmarks.run_all()
    elapsed = time.perf_counter() - t0
    rows = [c.to_dict() for c in checks]
    write_json("validation.json", {"seconds": elapsed, "n_checks": len(rows), "checks": rows})

    lines = [
        "| Case | Quantity | Mesh | FE | Reference | Error | Tolerance |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for c in checks:
        kind = "" if c.error_kind == "relative" else " (scaled)"
        # Patch-test rows store the error itself (reference 0, scale 1): only the
        # Error cell applies.
        is_error_row = c.error_kind == "scaled" and c.reference == 0.0 and c.scale == 1.0
        fe, ref = ("-", "-") if is_error_row else (f"{c.computed:,.6g}", f"{c.reference:,.6g}")
        lines.append(
            f"| {c.case} | {c.quantity} | {c.mesh} | {fe} | {ref} | "
            f"{c.error:.1e}{kind} | {_fmt_tol(c.tolerance)} |"
        )
    table = RESULTS / "validation_table.md"
    table.write_text("\n".join(lines) + "\n")
    print(f"wrote {table.relative_to(ROOT)}")
    failed = [c for c in checks if not c.passed]
    print(f"{len(checks) - len(failed)}/{len(checks)} checks within tolerance ({elapsed:.1f} s)")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
