import numpy as np
import pytest
import records
from differences import force_of, slopes, stress_of
from poisson_convergence import JITTER, SEED, orders
from transient_convergence import CASES, decaying, growing, study

from adaptfem.transient import at


@pytest.fixture(scope="module")
def results():
    return study()


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("solution", [growing, decaying])
def test_exact_solutions_against_differences(case, solution):
    (lam, mu, beta), (capacity, conductivity, reference) = CASES[case]
    loading, heating, exact = solution(*CASES[case])
    x, y = np.random.default_rng(0).uniform(0, 1, (2, 50))
    time, step = 0.7, 1e-5
    force, displacement, traction = at(time, loading)
    source, temperature, flux = at(time, heating)
    elastic_stress, exact_temperature, gradient = at(time, exact)

    def stress(x, y):
        xx, yy, xy = elastic_stress(x, y)
        return xx - beta * temperature(x, y), yy - beta * temperature(x, y), xy

    def content(t):
        (along_x, _), (_, along_y) = slopes(at(t, loading)[1], x, y)
        return capacity * at(t, heating)[1](x, y) + reference * beta * (along_x + along_y)

    def agree(found, expected):
        return np.allclose(found, expected, rtol=0, atol=1e-6)

    assert np.array_equal(exact_temperature(x, y), temperature(x, y))
    assert agree(elastic_stress(x, y), stress_of(displacement, (lam, mu), x, y))
    assert agree(force(x, y), force_of(stress, x, y))
    assert agree(gradient(x, y), slopes(temperature, x, y))
    (xx, _), (_, yy) = slopes(gradient, x, y)
    change = (content(time + step) - content(time - step)) / (2 * step)
    assert agree(source(x, y), change - conductivity * (xx + yy))
    assert agree(flux(x, y), conductivity * slopes(temperature, x, y)[0])
    assert agree(traction(x, y), stress(x, y)[:0:-1])


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("mesh", JITTER)
@pytest.mark.parametrize("k", [1, 2])
def test_last_orders_in_space(results, case, mesh, k):
    rows = results["space"][case][mesh][f"P{k}"]
    expected = {
        "displacement_l2_error": k + 1,
        "displacement_energy_error": k,
        "temperature_l2_error": k + 1,
        "temperature_h1_error": k,
    }
    last = {error: orders(rows, error)[-1] for error in expected}
    assert last == pytest.approx(expected, abs=0.05)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("error", ["energy_error", "conduction_error", "error"])
def test_last_two_orders_in_time(results, case, error):
    assert orders(results["time"][case], error, "step")[-2:] == pytest.approx(1, abs=0.05)


def test_stored_results_are_reproduced(results):
    stored = records.read("transient_convergence")
    assert stored["seed"] == SEED
    for case, meshes in results["space"].items():
        for mesh, elements in meshes.items():
            for element, rows in elements.items():
                old_rows = stored["data"]["space"][case][mesh][element]
                for new, old in zip(rows, old_rows, strict=True):
                    assert new == pytest.approx(old, rel=1e-6)
    for case, rows in results["time"].items():
        for new, old in zip(rows, stored["data"]["time"][case], strict=True):
            assert new == pytest.approx(old, rel=1e-6)
