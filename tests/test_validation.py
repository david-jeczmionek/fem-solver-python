"""Every analytical benchmark in femsolver.benchmarks must meet its stated tolerance."""

import pytest

from femsolver import benchmarks

EXPECTED_CHECKS = 46  # README and results/validation.json


@pytest.mark.parametrize("case", sorted(benchmarks.CASES))
def test_benchmark(case):
    checks = benchmarks.CASES[case]()
    assert checks
    for c in checks:
        assert c.passed, (
            f"{c.case} / {c.quantity}: computed {c.computed:.6g}, reference {c.reference:.6g}, "
            f"error {c.error:.3g} > tolerance {c.tolerance:.3g}"
        )


def test_check_error_and_pass_logic():
    rel = benchmarks.Check("c", "q", computed=1.1, reference=1.0, tolerance=0.2)
    assert rel.error == pytest.approx(0.1) and rel.passed
    assert not benchmarks.Check("c", "q", 1.3, 1.0, 0.2).passed
    scaled = benchmarks.Check("c", "q", 3.0, 1.0, 0.5, error_kind="scaled", scale=10.0)
    assert scaled.error == pytest.approx(0.2) and scaled.passed
    assert not benchmarks.Check("c", "q", 3.0, 1.0, 0.1, error_kind="scaled", scale=10.0).passed
    assert benchmarks.Check("c", "q", 1.0 + 0.25, 1.0, 0.25).passed  # error == tolerance


def test_number_of_checks_is_fixed():
    assert len(benchmarks.run_all()) == EXPECTED_CHECKS


def test_plane_strain_cylinder_matches_plane_strain_formula():
    from femsolver import problems

    pr = problems.thick_cylinder("Q8", 8, 16)
    assert pr.model.material.plane == "strain"
    E, nu, a, b, p = problems.E_REF, problems.NU_REF, 1.0, 2.0, 1.0
    A = p * a**2 / (b**2 - a**2)
    u_r = (1 + nu) * A / E * ((1 - 2 * nu) * a + b**2 / a)
    ua = pr.solution.displacement[problems.node_at(pr.mesh, (a, 0.0)), 0]
    assert ua == pytest.approx(u_r, rel=1e-5)
