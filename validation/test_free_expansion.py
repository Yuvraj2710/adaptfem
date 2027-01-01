import pytest
import records
from elasticity_convergence import study
from free_expansion import measure
from poisson_convergence import JITTER, SEED, orders
from thermoelastic_convergence import MATERIALS


@pytest.fixture(scope="module")
def results():
    return study(MATERIALS, measure)


@pytest.mark.parametrize("case", MATERIALS)
@pytest.mark.parametrize("mesh", JITTER)
def test_p1_has_a_false_stress_of_order_one(results, case, mesh):
    rows = results[case][mesh]["P1"]
    assert orders(rows, "stress")[-2:] == pytest.approx(1, abs=0.02)


@pytest.mark.parametrize("case", MATERIALS)
@pytest.mark.parametrize("mesh", JITTER)
def test_p2_has_no_stress(results, case, mesh):
    assert max(row["stress"] for row in results[case][mesh]["P2"]) < 1e-10


def test_stored_results_are_reproduced(results):
    stored = records.read("free_expansion")
    assert stored["seed"] == SEED
    for case, meshes in results.items():
        for mesh, elements in meshes.items():
            for element, rows in elements.items():
                for new, old in zip(rows, stored["data"][case][mesh][element], strict=True):
                    # The stress of P2 is round-off, which is different on every platform.
                    assert new == pytest.approx(old, rel=1e-6, abs=1e-10)
