import numpy as np
import pytest
import records
from differences import force_of, slopes, stress_of
from poisson_convergence import JITTER, SEED, orders
from transient_convergence import CASES, decaying, growing, published_steps_estimate, study

from adaptfem.lagrange import Space
from adaptfem.mesh import unit_square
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


def test_published_estimate_worked_out_by_hand():
    """In two steps the temperature changes by 2 x and by y, whose squared slopes are 4 and 1."""
    space = Space(unit_square(2), 1)
    x, y = space.nodes.T
    found = published_steps_estimate(
        space, (9, 7, 5), [1, 1.5, 3.5], np.array([x, 3 * x, 3 * x + y])
    )
    assert found == pytest.approx(np.sqrt(7 / 5 * (0.5 * 4 + 2 * 1) / 3), rel=1e-12)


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
@pytest.mark.parametrize("mesh", JITTER)
def test_orders_of_the_temperature_of_the_first_state(results, case, mesh):
    """With P2 up to half an order is lost, because the error of the dilation has the order k.

    How much of it shows on these meshes depends on the strength of the coupling.
    """
    for k, norm, order in ((1, "l2", 2), (1, "h1", 1), (2, "l2", 3), (2, "h1", 2)):
        rows = results["space"][case][mesh][f"P{k}"]
        last = orders(rows, f"first_temperature_{norm}_error")[-1]
        if k == 1:
            assert last == pytest.approx(order, abs=0.05)
        else:
            assert order - 0.55 < last < order - 0.2


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("error", ["energy_error", "conduction_error", "error"])
def test_last_two_orders_in_time(results, case, error):
    assert orders(results["time"][case], error, "step")[-2:] == pytest.approx(1, abs=0.05)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("mesh", JITTER)
def test_estimate_falls_like_the_error_of_the_mesh(results, case, mesh):
    """Without the first step their ratio hardly changes from one mesh to the next."""
    for rows in results["space"][case][mesh].values():
        for start, most in (("", 1.2), ("later_", 1.03)):
            indices = [row[f"{start}estimate"] / row[f"{start}error"] for row in rows]
            assert min(indices) > 1
            assert max(indices) < most * min(indices)


def test_parts_of_the_estimate_without_an_error_from_the_mesh(results):
    """The part of the steps is close to the error.

    The part of the mesh is not zero, because the residual between the times is multiplied by the
    size of the triangles. It is halved with it.
    """
    runs = [results["time"]["plane strain"], *results["time_on_finer_meshes"].values()]
    for coarse, *finer in zip(*runs, strict=True):
        for row in (coarse, *finer):
            assert 1 < row["steps_estimate"] / row["error"] < 1.15
        parts = [row["mesh_estimate"] for row in (coarse, *finer)]
        assert np.divide(parts[1:], parts[:-1]) == pytest.approx(0.5, abs=0.02)


def test_stored_results_are_reproduced(results):
    stored = records.read("transient_convergence")
    assert stored["seed"] == SEED
    for case, meshes in results["space"].items():
        for mesh, elements in meshes.items():
            for element, rows in elements.items():
                old_rows = stored["data"]["space"][case][mesh][element]
                for new, old in zip(rows, old_rows, strict=True):
                    assert new == pytest.approx(old, rel=1e-6)
    for part in ("time", "time_on_finer_meshes"):
        assert list(results[part]) == list(stored["data"][part])
        for name, rows in results[part].items():
            for new, old in zip(rows, stored["data"][part][name], strict=True):
                assert new == pytest.approx(old, rel=1e-6)
