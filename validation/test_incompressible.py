import numpy as np
import pytest
import records
from differences import force_of, stress_of
from incompressible import RATIOS, displacement, exact_solution, study
from poisson_convergence import SEED, orders

from adaptfem.elasticity import plane_strain


@pytest.fixture(scope="module")
def results():
    return study()


@pytest.mark.parametrize("nu", [0.3, 0.49])
def test_exact_solution(nu):
    material = plane_strain(1, nu)
    stress, force = exact_solution(material)
    x, y = np.random.default_rng(0).uniform(0, 1, (2, 50))
    assert np.allclose(stress(x, y), stress_of(displacement, material, x, y), rtol=0, atol=1e-7)
    assert np.allclose(force(x, y), force_of(stress, x, y), rtol=0, atol=1e-7)
    for side in (0, 1):
        assert np.allclose([displacement(x, side), displacement(side, y)], 0, atol=1e-15)


def last_orders(studies):
    return [orders(rows, "relative_energy_error")[-1] for rows in studies.values()]


def test_p1_locks(results):
    studies = results["plane strain"]["P1"]
    measured = last_orders(studies)
    assert measured[0] == pytest.approx(1, abs=0.05) and measured[-1] < 0.02
    assert np.all(np.diff(measured) < 0)
    # The computed displacement is almost zero on all meshes, so the error is the whole solution.
    assert min(row["relative_energy_error"] for row in studies["0.49999"]) > 0.99


def test_p2_loses_about_one_order(results):
    measured = last_orders(results["plane strain"]["P2"])
    assert measured[0] == pytest.approx(2, abs=0.05) and measured[-1] == pytest.approx(1, abs=0.1)
    assert np.all(np.diff(measured) < 0)


@pytest.mark.parametrize("element", ["P1", "P2"])
def test_stress_is_useless_close_to_one_half(results, element):
    last = [rows[-1]["relative_stress_error"] for rows in results["plane strain"][element].values()]
    assert last[0] < 0.2 and last[-1] > 3
    assert np.all(np.diff(last) > 0)


def test_stress_of_p2_is_usable_at_the_centers(results):
    """Inside the triangles it oscillates, but this has hardly any effect on its mean."""
    error = "relative_stress_error_at_centers"
    p1, p2 = (list(results["plane strain"][element].values()) for element in ("P1", "P2"))
    assert max(rows[-1][error] for rows in p2) < 0.07
    assert min(orders(rows, error)[-1] for rows in p2) > 1
    assert p1[-1][-1][error] > 3


def last_index(studies):
    last = [rows[-1] for rows in studies.values()]
    return np.array([row["relative_estimate"] / row["relative_energy_error"] for row in last])


@pytest.mark.parametrize(("element", "factor"), [("P1", 50), ("P2", 300)])
def test_estimate_is_far_too_large_close_to_one_half(results, element, factor):
    index = last_index(results["plane strain"][element])
    assert np.all(np.diff(index) > 0) and index[-1] > factor
    # The growth that the theory allows is not exceeded.
    lam, mu = np.array([plane_strain(1, nu) for nu in RATIOS]).T
    assert np.all(np.diff(index / np.sqrt((lam + mu) / mu)) < 0)


@pytest.mark.parametrize("k", [1, 2])
def test_plane_stress_is_not_affected(results, k):
    studies = results["plane stress"][f"P{k}"]
    assert last_orders(studies) == pytest.approx([k] * len(studies), abs=0.06)
    for error, factor in {"relative_energy_error": 1.15, "relative_stress_error": 1.5}.items():
        last = [rows[-1][error] for rows in studies.values()]
        assert max(last) < factor * min(last)
    assert max(last_index(studies)) < 1.2 * min(last_index(studies))


def test_stored_results_are_reproduced(results):
    stored = records.read("incompressible")
    assert stored["seed"] == SEED
    for case, elements in results.items():
        for element, studies in elements.items():
            for nu, rows in studies.items():
                for new, old in zip(rows, stored["data"][case][element][nu], strict=True):
                    assert new == pytest.approx(old, rel=1e-6)
