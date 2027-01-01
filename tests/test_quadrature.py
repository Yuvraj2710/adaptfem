from math import factorial

import numpy as np
import pytest

from adaptfem.quadrature import interval_rule, triangle_rule


@pytest.mark.parametrize("degree", range(11))
def test_interval_rule_is_exact_up_to_its_degree(degree):
    x, weights = interval_rule(degree)
    for power in range(degree + 1):
        assert weights @ x**power == pytest.approx(1 / (power + 1), rel=1e-12)


@pytest.mark.parametrize("degree", range(11))
def test_triangle_rule_is_exact_up_to_its_degree(degree):
    points, weights = triangle_rule(degree)
    x, y = points.T
    for i in range(degree + 1):
        for j in range(degree + 1 - i):
            # Integrating over y first leaves the Beta integral of x^i (1 - x)^(j + 1) / (j + 1).
            exact = factorial(i) * factorial(j) / factorial(i + j + 2)
            assert weights @ (x**i * y**j) == pytest.approx(exact, rel=1e-12)


@pytest.mark.parametrize("degree", range(11))
def test_triangle_rule_has_positive_weights_and_points_inside(degree):
    points, weights = triangle_rule(degree)
    assert np.all(weights > 0)
    assert np.all(points > 0) and np.all(points.sum(axis=1) < 1)
