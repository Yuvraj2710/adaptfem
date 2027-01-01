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


@pytest.mark.parametrize("mesh", JITTER)
@pytest.mark.parametrize("element", ["P1", "P2"])
def test_effectivity_index_stays_the_same(results, mesh, element):
    """From the first to the last mesh the error itself falls by a factor of 32 or 1000."""
    index = [row["estimate"] / row["h1_error"] for row in results[mesh][element]]
    assert max(index) < 1.05 * min(index)


def test_stored_results_are_reproduced(results):
    stored = records.read("poisson_convergence")
    assert stored["seed"] == SEED
    for mesh, elements in results.items():
        for element, rows in elements.items():
            for new, old in zip(rows, stored["data"][mesh][element], strict=True):
                # Round-off differs between platforms, but changes the errors by less than this.
                assert new == pytest.approx(old, rel=1e-6)
