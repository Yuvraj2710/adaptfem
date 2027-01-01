import numpy as np
import pytest

from adaptfem.assembly import boundary_load, load, mass, pressure_load, stiffness
from adaptfem.lagrange import Space
from adaptfem.mesh import unit_square


@pytest.fixture(params=[1, 2])
def space(request):
    return Space(unit_square(3, jitter=0.25, seed=1), request.param)


def polynomial(space, linear, quadratic):
    """Nodal values of a polynomial that the space contains."""
    return (linear if space.degree == 1 else quadratic)(*space.nodes.T)


def test_stiffness_gives_the_energy_of_a_polynomial(space):
    u = polynomial(space, lambda x, y: 2 * x - 3 * y, lambda x, y: x**2 + x * y)
    v = polynomial(space, lambda x, y: x + y, lambda x, y: y**2)
    # The gradients of the two quadratics are (2x + y, x) and (0, 2y).
    energy, mixed = (13, -1) if space.degree == 1 else (3, 1 / 2)
    assert u @ (stiffness(space) @ u) == pytest.approx(energy, rel=1e-12)
    assert u @ (stiffness(space) @ v) == pytest.approx(mixed, rel=1e-12)


def test_mass_gives_the_integral_of_a_product(space):
    u = polynomial(space, lambda x, y: x, lambda x, y: x**2)
    v = polynomial(space, lambda x, y: y, lambda x, y: y**2)
    integral = 1 / 4 if space.degree == 1 else 1 / 9
    assert u @ (mass(space) @ v) == pytest.approx(integral, rel=1e-12)


def test_load_gives_the_integral_of_source_and_polynomial(space):
    k = space.degree
    u = polynomial(space, lambda x, y: x, lambda x, y: x**2)
    vector = load(space, lambda x, y: x ** (k + 1) * y)
    assert vector @ u == pytest.approx(1 / (2 * k + 2) / 2, rel=1e-12)


def test_load_accepts_a_constant_source(space):
    assert load(space, lambda x, y: 3.0).sum() == pytest.approx(3, rel=1e-12)


def test_pressure_load_gives_the_integral_of_pressure_and_divergence(space):
    pressure = polynomial(space, lambda x, y: 1 + x, lambda x, y: x * y)
    u_x = polynomial(space, lambda x, y: 2 * x + y, lambda x, y: x**2 + y**2)
    u_y = polynomial(space, lambda x, y: x - 5 * y, lambda x, y: 3 * x * y)
    # The divergence is -3 for the linear displacement and 5x for the quadratic one.
    vector = pressure_load(space, pressure)
    expected = -9 / 2 if space.degree == 1 else 5 / 6
    assert np.sum(vector * np.column_stack([u_x, u_y])) == pytest.approx(expected, rel=1e-12)


def test_boundary_load_gives_the_integral_along_a_side(space):
    k, right = space.degree, space.mesh.boundary_edges_where(lambda x, y: x == 1)
    vector = boundary_load(space, lambda x, y: x * y**3, right)
    assert vector @ space.nodes[:, 1] ** k == pytest.approx(1 / (k + 4), rel=1e-12)
