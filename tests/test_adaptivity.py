import numpy as np
import pytest

from adaptfem.adaptivity import mark


@pytest.mark.parametrize("fraction", [0.1, 0.5, 0.9, 1])
def test_marked_triangles_are_the_fewest_that_hold_the_fraction(fraction):
    indicators = np.random.default_rng(0).exponential(size=50)
    marked = mark(indicators, fraction)
    inside, outside = indicators[marked], np.delete(indicators, marked)
    goal = fraction * indicators.sum()
    assert np.all(outside < inside.min())
    assert inside.sum() >= goal
    assert inside.sum() - inside.min() < goal


def test_round_off_does_not_change_the_marking():
    random = np.random.default_rng(0)
    pairs = np.repeat(random.uniform(1, 2, 20), 2)
    marked = mark(pairs, 0.5)
    assert np.array_equal(marked[1::2], marked[::2] + 1)
    for _ in range(10):
        noise = 1e-12 * random.uniform(-1, 1, len(pairs))
        assert np.array_equal(mark(pairs * (1 + noise), 0.5), marked)
