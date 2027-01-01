import numpy as np
import pytest
import records
from differences import force_of, stress_of
from elasticity_convergence import MATERIALS, displacement, exact_solution, study
from poisson_convergence import JITTER, SEED, orders


@pytest.fixture(scope="module")
def results():
    return study()


@pytest.mark.parametrize("case", MATERIALS)
def test_exact_stress_and_force_against_differences(case):
    material = MATERIALS[case]
    stress, force = exact_solution(material)
    x, y = np.random.default_rng(0).uniform(0, 1, (2, 50))
    assert np.allclose(stress(x, y), stress_of(displacement, material, x, y), rtol=0, atol=1e-8)
    assert np.allclose(force(x, y), force_of(stress, x, y), rtol=0, atol=1e-8)


@pytest.mark.parametrize("case", MATERIALS)
@pytest.mark.parametrize("mesh", JITTER)
@pytest.mark.parametrize("k", [1, 2])
def test_last_two_orders(results, case, mesh, k):
    rows = results[case][mesh][f"P{k}"]
    assert orders(rows, "l2_error")[-2:] == pytest.approx(k + 1, abs=0.05)
    assert orders(rows, "energy_error")[-2:] == pytest.approx(k, abs=0.05)


@pytest.mark.parametrize("case", MATERIALS)
@pytest.mark.parametrize("mesh", JITTER)
@pytest.mark.parametrize("element", ["P1", "P2"])
def test_effectivity_index_stays_the_same(results, case, mesh, element):
    index = [row["estimate"] / row["energy_error"] for row in results[case][mesh][element]]
    assert index == pytest.approx([index[-1]] * len(index), rel=0.03)


def test_stored_results_are_reproduced(results):
    stored = records.read("elasticity_convergence")
    assert stored["seed"] == SEED
    for case, meshes in results.items():
        for mesh, elements in meshes.items():
            for element, rows in elements.items():
                for new, old in zip(rows, stored["data"][case][mesh][element], strict=True):
                    # Round-off differs between platforms, but changes the errors by less.
                    assert new == pytest.approx(old, rel=1e-6)
