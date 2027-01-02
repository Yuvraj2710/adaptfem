import numpy as np
import pytest
import records
from differences import slopes, stress_of
from heated_corner import (
    FACTORS,
    MATERIAL,
    RATES,
    exact_slopes,
    exact_temperature,
    expansion,
    refined,
    solve_and_estimate,
    study,
)
from refinement import rate

from adaptfem.assembly import boundary_load, stiffness


def test_exact_solution():
    random = np.random.default_rng(0)
    turn, radius = random.uniform(0.3, 1.5 * np.pi - 0.3, 100), random.uniform(0.4, 0.9, 100)
    x, y = radius * np.cos(turn), radius * np.sin(turn)
    assert np.allclose(slopes(exact_temperature, x, y), exact_slopes(x, y), rtol=0, atol=1e-9)
    # There is no heat source.
    (along_x, _), (_, along_y) = slopes(exact_slopes, x, y)
    assert np.allclose(along_x + along_y, 0, atol=1e-8)
    # The elastic stress of the displacement is the one that the temperature takes away.
    *elastic, beta = MATERIAL
    pressure = beta * exact_temperature(x, y)
    expected = pressure, pressure, 0 * pressure
    assert np.allclose(stress_of(expansion, elastic, x, y), expected, rtol=0, atol=1e-8)
    # At the corner, one side has the temperature 0 and no heat flows through the other one.
    s = np.linspace(0.1, 1, 10)
    assert np.allclose(exact_temperature(s, 0 * s), 0, atol=1e-15)
    assert np.allclose(exact_slopes(0 * s, -s)[0], 0, atol=1e-15)


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("name", ["uniform", "adaptive"])
def test_integrated_error_against_boundary_integrals(name, degree):
    """Integration by parts gives the error of the temperature without an integral near the corner.

    The temperature is harmonic. On each side at the corner either the temperature and the discrete
    one are zero, or the flux is.
    """

    def flux(x, y):
        slope_x, slope_y = exact_slopes(x, y)
        sides = [x == 1, x == -1, y == 1, y == -1]
        return np.select(sides, [slope_x, -slope_x, slope_y, -slope_y])

    for space, row in refined(name, degree, 1000):
        (_, temperature), _ = solve_and_estimate(space)
        outside = space.mesh.boundary_edges_where(lambda x, y: np.maximum(abs(x), abs(y)) == 1)
        energy = boundary_load(
            space, lambda x, y: flux(x, y) * exact_temperature(x, y), outside
        ).sum()
        mixed = boundary_load(space, flux, outside) @ temperature
        error = energy - 2 * mixed + temperature @ (stiffness(space) @ temperature)
        # Adapted meshes keep long edges on the other sides. They limit the accuracy of this check.
        assert row["relative_temperature_error"] == pytest.approx(np.sqrt(error / energy), rel=3e-5)


@pytest.fixture(scope="module")
def results():
    return study()


@pytest.mark.parametrize("error", RATES)
@pytest.mark.parametrize("refinement", ["uniform", "adaptive"])
@pytest.mark.parametrize("element", ["P1", "P2"])
def test_rate(results, error, refinement, element):
    measured = rate(results[refinement][element], error)
    assert measured == pytest.approx(RATES[error][refinement][element], abs=0.03)


def ratios(rows, estimate, error):
    return np.array([row[estimate] / row[error] for row in rows])


@pytest.mark.parametrize("element", ["P1", "P2"])
def test_effectivity_index(results, element):
    """It stays bounded, except for the stress alone on uniform meshes.

    There the estimate follows the temperature, whose error falls more slowly.
    """
    uniform, adaptive = results["uniform"][element], results["adaptive"][element]
    for rows, error in (
        (uniform, "relative_combined_error"),
        (adaptive, "relative_combined_error"),
        (adaptive, "relative_energy_error"),
    ):
        index = ratios(rows, "relative_estimate", error)
        assert max(index) < 1.6 * min(index)
    assert np.all(np.diff(ratios(uniform, "relative_estimate", "relative_energy_error")) > 0)


@pytest.mark.parametrize(("element", "power", "most"), [("P1", 1 / 2, 0.45), ("P2", 1, 0.7)])
def test_estimate_without_the_temperature(results, element, power, most):
    """The temperature loses its rate, but the stress is as accurate as before."""
    runs = results["adaptive"][element], results["adaptive, stress only"][element]
    assert rate(runs[1], "relative_temperature_error") < most
    whole, part = (
        rows[-1]["relative_energy_error"] * rows[-1]["unknowns"] ** power for rows in runs
    )
    assert part == pytest.approx(whole, rel=0.1)


def test_only_the_area_of_the_domain_gives_an_upper_bound(results):
    """With the other factors, the ratio of estimate and error falls with every refinement."""
    for rows in results["free expansion"].values():
        changes = {name: np.diff(ratios(rows, name, "energy_error")) for name in FACTORS}
        assert np.all(changes["area of the domain"] > 0)
        assert np.all(changes["squared longest edge"] < 0)
        assert np.all(changes["zero"] < 0)
    last = results["free expansion"]["P2"][-1]
    assert last["zero"] < last["energy_error"] / 3


def test_stored_results_are_reproduced(results):
    stored = records.read("heated_corner")["data"]
    for name, elements in results.items():
        for element, rows in elements.items():
            for new, old in zip(rows, stored[name][element], strict=True):
                assert new == pytest.approx(old, rel=1e-6)
