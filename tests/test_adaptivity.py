from itertools import islice

import numpy as np
import pytest

from adaptfem.adaptivity import adapt, mark
from adaptfem.lagrange import Space
from adaptfem.mesh import refine_uniformly, unit_square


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


def test_loop_refines_where_the_indicators_are_large():
    def solve(space):
        """Pretend that the error sits in the two triangles at the point (0, 0)."""
        corners = space.mesh.points[space.mesh.triangles]
        at_point = np.all(corners == 0, axis=2).any(axis=1)
        return space.nodes[:, 0], np.where(at_point, 1, 1e-6)

    rounds = islice(adapt(Space(unit_square(2), 2), solve), 4)
    for number, (space, u, indicators) in enumerate(rounds):
        assert space.degree == 2 and len(u) == len(space.nodes)
        assert space.mesh.areas[indicators == 1] == pytest.approx([1 / 8 / 4**number] * 2)
        assert space.mesh.areas.max() == 1 / 8


def test_loop_uses_the_given_fraction():
    def solve(space):
        return None, np.arange(1, len(space.mesh.triangles) + 1)

    rounds = islice(adapt(Space(unit_square(2), 1), solve, fraction=1), 3)
    assert [len(space.mesh.triangles) for space, *_ in rounds] == [8, 32, 128]


def test_loop_uses_the_given_refinement():
    def solve(space):
        return None, np.arange(1, len(space.mesh.triangles) + 1)

    def refine(mesh, marked):
        assert np.array_equal(marked, mark(np.arange(1, len(mesh.triangles) + 1), 0.5))
        return refine_uniformly(mesh)

    rounds = islice(adapt(Space(unit_square(2), 2), solve, refine=refine), 3)
    assert [(space.degree, len(space.mesh.triangles)) for space, *_ in rounds] == [
        (2, 8),
        (2, 32),
        (2, 128),
    ]
