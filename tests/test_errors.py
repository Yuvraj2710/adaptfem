import pytest

from adaptfem.errors import h1_seminorm_error, l2_error
from adaptfem.lagrange import Space
from adaptfem.mesh import unit_square


@pytest.mark.parametrize("k", [1, 2])
def test_errors_of_a_known_difference(k):
    space = Space(unit_square(3, jitter=0.25, seed=1), k)
    x, y = space.nodes.T
    u = x**k + 2 * y
    # The exact solution differs from u by x y, whose gradient is (y, x).
    l2 = l2_error(space, u, lambda x, y: x**k + 2 * y + x * y)
    h1 = h1_seminorm_error(space, u, lambda x, y: (k * x ** (k - 1) + y, 2 + x))
    assert l2 == pytest.approx(1 / 3, rel=1e-12)
    assert h1 == pytest.approx((2 / 3) ** 0.5, rel=1e-12)
