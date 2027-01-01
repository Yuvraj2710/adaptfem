import numpy as np
import pytest

from adaptfem.errors import energy_error, h1_seminorm_error, l2_error, stress_error
from adaptfem.lagrange import Space
from adaptfem.mesh import Mesh, unit_square
from adaptfem.quadrature import interval_rule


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


@pytest.mark.parametrize("k", [1, 2])
def test_energy_and_stress_of_a_known_difference(k):
    """The exact displacement differs from u by (x y, 0), whose strain is ((y, x/2), (x/2, 0))."""
    space, lam, mu = Space(unit_square(3, jitter=0.25, seed=1), k), 5.0, 2.0
    x, y = space.nodes.T
    u = np.column_stack([x**k, 2 * y])

    def exact_stress(x, y):
        slope = k * x ** (k - 1) + y
        dilation = lam * (slope + 2)
        return dilation + 2 * mu * slope, dilation + 4 * mu, mu * x

    # The squares of y, and of the strain with y^2 + x^2 / 2, integrate to 1/3 and 1/2.
    expected = (lam / 3 + 2 * mu / 2) ** 0.5
    assert energy_error(space, u, (lam, mu), exact_stress) == pytest.approx(expected, rel=1e-12)
    # The stress differs by lam y + 2 mu y, lam y and mu x.
    expected = (((lam + 2 * mu) ** 2 + lam**2 + 2 * mu**2) / 3) ** 0.5
    assert stress_error(space, u, (lam, mu), exact_stress) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("k", [1, 2])
def test_a_wrong_temperature_counts_as_an_error_of_the_stress(k):
    """The displacement is exact, and the exact temperature differs by x y from the given one.

    The given temperature has the degree of the strain, so the stress uses all of it.
    """
    space = Space(unit_square(3, jitter=0.25, seed=1), k)
    lam, mu, beta = material = 5.0, 2.0, 3.0
    x, y = space.nodes.T
    u, temperature = np.column_stack([2 * x, y]), x ** (k - 1)

    def exact_stress(x, y):
        normal = 3 * lam - beta * (x ** (k - 1) + x * y)
        return normal + 4 * mu, normal + 2 * mu, 0

    # The error is the pressure beta x y in both directions. It compresses the body by the strain
    # beta x y / (2 lam + 2 mu) in both, and the square of x y integrates to 1/9.
    arguments = space, u, material, exact_stress, None, temperature
    assert energy_error(*arguments) == pytest.approx(beta / 3 / (lam + mu) ** 0.5, rel=1e-12)
    assert stress_error(*arguments) == pytest.approx(beta / 3 * 2**0.5, rel=1e-12)


@pytest.mark.parametrize("vertex", [0, 1, 2])
def test_errors_at_a_singular_point(vertex):
    points = np.array([(0.1, 0.2), (1, 0.4), (0.4, 1)])
    space, corner = Space(Mesh(points, [(0, 1, 2)]), 1), points[vertex]

    def exact(x, y):
        return np.hypot(x - corner[0], y - corner[1]) ** (2 / 3)

    def gradient(x, y):
        factor = 2 / 3 * exact(x, y) ** -2
        return factor * (x - corner[0]), factor * (y - corner[1])

    # A function that grows like s^p from the vertex to the opposite edge has an integral of
    # 2 area / (p + 2) times its mean along that edge, where it is smooth.
    (a, b), (t, weights) = np.delete(points, vertex, axis=0), interval_rule(60)
    edge = exact(*(a[:, None] * (1 - t) + b[:, None] * t))
    l2 = 2 * space.mesh.areas[0] / (4 / 3 + 2) * weights @ edge**2
    h1 = 2 * space.mesh.areas[0] / (-2 / 3 + 2) * weights @ (4 / 9 / edge)
    u = np.zeros(3)
    assert l2_error(space, u, exact, corner) == pytest.approx(l2**0.5, rel=1e-12)
    assert h1_seminorm_error(space, u, gradient, corner) == pytest.approx(h1**0.5, rel=1e-12)


def test_singular_point_has_to_be_a_vertex():
    space = Space(unit_square(2), 1)
    with pytest.raises(ValueError, match="has to be a vertex"):
        l2_error(space, np.zeros(9), lambda x, y: x, (0.5, 0.4))
