import numpy as np
import pytest
import records
from poisson_convergence import orders
from thermal_incompressible import study


@pytest.fixture(scope="module")
def results():
    return study()


def last(results, element, key):
    """The values on the finest mesh for all of Poisson's ratios."""
    return np.array([rows[-1][key] for rows in results[element].values()])


def test_whole_temperature_gives_a_false_stress(results):
    """Close to 1/2 the error of P2 is larger than the exact stress, and that of P1 much larger."""
    errors = {
        element: abs(last(results, element, "hoop_stress_with_whole_temperature") - 1)
        for element in ("P1", "P2")
    }
    assert np.all(np.diff(list(errors.values())) > 0)
    assert errors["P1"][-1] > 500 and errors["P2"][-1] > 2


def test_hoop_stress_of_p2_stays_accurate(results):
    assert last(results, "P2", "hoop_stress") == pytest.approx(1, abs=0.003)


def test_stress_of_p2_is_usable_at_the_centers(results):
    assert last(results, "P2", "relative_stress_error")[-1] > 0.3
    assert max(last(results, "P2", "relative_stress_error_at_centers")) < 0.005


def test_p1_locks(results):
    measured = [orders(rows, "relative_energy_error")[-1] for rows in results["P1"].values()]
    assert measured[0] == pytest.approx(1, abs=0.01) and measured[-1] < 0.05
    assert np.all(np.diff(measured) < 0)
    assert last(results, "P1", "relative_stress_error_at_centers")[-1] > 20


def test_estimate_is_far_too_large_close_to_one_half(results):
    for element, least in (("P1", 100), ("P2", 1000)):
        estimates, errors = (
            last(results, element, key) for key in ("relative_estimate", "relative_energy_error")
        )
        assert np.all(np.diff(estimates / errors) > 0)
        assert estimates[-1] > least * errors[-1]


def test_stored_results_are_reproduced(results):
    stored = records.read("thermal_incompressible")
    assert stored["seed"] is None
    for element, studies in results.items():
        for ratio, rows in studies.items():
            for new, old in zip(rows, stored["data"][element][ratio], strict=True):
                assert new == pytest.approx(old, rel=1e-6)
