"""Run every analytical benchmark and write results/validation.json and a Markdown table."""

from __future__ import annotations

import time

from _common import RESULTS, ROOT, write_json

from femsolver import benchmarks


def main() -> None:
    t0 = time.perf_counter()
    checks = benchmarks.run_all()
    elapsed = time.perf_counter() - t0
    rows = [c.to_dict() for c in checks]
    write_json("validation.json", {"seconds": elapsed, "n_checks": len(rows), "checks": rows})

    lines = [
        "| Case | Quantity | Mesh | FE | Exact | Error | Tolerance |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for c in checks:
        kind = "" if c.error_kind == "relative" else " (scaled)"
        lines.append(
            f"| {c.case} | {c.quantity} | {c.mesh} | {c.computed:.6g} | {c.reference:.6g} | "
            f"{c.error:.1e}{kind} | {c.tolerance:.0e} |"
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
