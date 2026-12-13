"""Every analytical benchmark in femsolver.benchmarks must meet its stated tolerance."""

import pytest

from femsolver import benchmarks


@pytest.mark.parametrize("case", sorted(benchmarks.CASES))
def test_benchmark(case):
    checks = benchmarks.CASES[case]()
    assert checks
    for c in checks:
        assert c.passed, (
            f"{c.case} / {c.quantity}: computed {c.computed:.6g}, reference {c.reference:.6g}, "
            f"error {c.error:.3g} > tolerance {c.tolerance:.3g}"
        )
