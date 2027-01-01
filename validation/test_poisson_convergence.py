import pytest
import records
from poisson_convergence import JITTER, SEED, orders, study


@pytest.fixture(scope="module")
def results():
    return study()


@pytest.mark.parametrize("mesh", JITTER)
@pytest.mark.parametrize("k", [1, 2])
def test_last_two_orders(results, mesh, k):
    rows = results[mesh][f"P{k}"]
    assert orders(rows, "l2_error")[-2:] == pytest.approx(k + 1, abs=0.05)
    assert orders(rows, "h1_error")[-2:] == pytest.approx(k, abs=0.05)


def test_stored_results_are_reproduced(results):
    stored = records.read("poisson_convergence")
    assert stored["seed"] == SEED
    for mesh, elements in results.items():
        for element, rows in elements.items():
            for new, old in zip(rows, stored["data"][mesh][element], strict=True):
                # Round-off differs between platforms, but changes the errors by less than this.
                assert new == pytest.approx(old, rel=1e-6)
