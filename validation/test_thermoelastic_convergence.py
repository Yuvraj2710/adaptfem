import numpy as np
import pytest
import records
from differences import force_of, stress_of
from elasticity_convergence import displacement, study
from poisson_convergence import JITTER, SEED, orders, solution
from thermoelastic_convergence import MATERIALS, exact_solution, measure


@pytest.fixture(scope="module")
def results():
    return study(MATERIALS, measure)


@pytest.mark.parametrize("case", MATERIALS)
def test_exact_stress_and_force_against_differences(case):
    lam, mu, beta = MATERIALS[case]
    stress, force = exact_solution(MATERIALS[case])
    x, y = np.random.default_rng(0).uniform(0, 1, (2, 50))
    xx, yy, xy = stress_of(displacement, (lam, mu), x, y)
    pressure = beta * solution(x, y)
    expected = xx - pressure, yy - pressure, xy
    assert np.allclose(stress(x, y), expected, rtol=0, atol=1e-7)
    assert np.allclose(force(x, y), force_of(stress, x, y), rtol=0, atol=1e-7)


@pytest.mark.parametrize("case", MATERIALS)
@pytest.mark.parametrize("mesh", JITTER)
@pytest.mark.parametrize("k", [1, 2])
def test_last_two_orders(results, case, mesh, k):
    rows = results[case][mesh][f"P{k}"]
    assert orders(rows, "l2_error")[-2:] == pytest.approx(k + 1, abs=0.05)
    assert orders(rows, "energy_error")[-2:] == pytest.approx(k, abs=0.05)


@pytest.mark.parametrize("case", MATERIALS)
@pytest.mark.parametrize("element", ["P1", "P2"])
def test_temperature_adds_a_little_to_the_error_of_the_stress(results, case, element):
    """The stress leaves out a part of the temperature, which costs accuracy here but no order."""
    without = records.read("elasticity_convergence")["data"]
    for mesh in JITTER:
        last, smaller = (r[case][mesh][element][-1]["energy_error"] for r in (results, without))
        assert 1.02 < last / smaller < 1.12


@pytest.mark.parametrize("case", MATERIALS)
@pytest.mark.parametrize("mesh", JITTER)
@pytest.mark.parametrize("element", ["P1", "P2"])
@pytest.mark.parametrize("error", ["energy_error", "combined_error"])
def test_effectivity_index_stays_the_same(results, case, mesh, element, error):
    index = [row["estimate"] / row[error] for row in results[case][mesh][element]]
    assert index == pytest.approx([index[-1]] * len(index), rel=0.03)


def test_stored_results_are_reproduced(results):
    stored = records.read("thermoelastic_convergence")
    assert stored["seed"] == SEED
    for case, meshes in results.items():
        for mesh, elements in meshes.items():
            for element, rows in elements.items():
                for new, old in zip(rows, stored["data"][case][mesh][element], strict=True):
                    assert new == pytest.approx(old, rel=1e-6)
