import numpy as np
import pytest
from space_time import errors

from adaptfem.lagrange import Space
from adaptfem.mesh import unit_square

MATERIAL = LAM, MU, _ = 3.0, 2.0, None
HEAT = CAPACITY, CONDUCTIVITY, REFERENCE = 5.0, 7.0, 0.5
TIMES = np.array([0, 0.5, 2])


def check(found, energy, conducted, tolerance):
    """energy is twice the largest energy, and conducted the second part of the squared error."""
    squares = {name: value**2 for name, value in found.items()}
    expected = {"energy_error": energy, "conduction_error": conducted, "error": energy + conducted}
    assert squares == pytest.approx(expected, rel=tolerance)


@pytest.mark.parametrize("degree", [1, 2])
def test_norm_of_exact_fields(degree):
    """The gradient of the temperature changes like the fourth root of the time at the start."""
    space = Space(unit_square(2), degree)
    exact = (
        lambda x, y, t: (0 * x, 0 * x, MU * (1 - t) + 0 * x),
        lambda x, y, t: t**0.25 * x,
        lambda x, y, t: (t**0.25 + 0 * x, 0 * x),
    )
    zero = np.zeros((3, len(space.nodes), 2)), np.zeros((3, len(space.nodes)))
    # Twice the energy of a shear stress s is s^2 / mu. The sum is largest at the last time.
    energy = MU + CAPACITY / REFERENCE * np.sqrt(2) / 3
    conducted = CONDUCTIVITY / REFERENCE * 2 / 3 * 2**1.5
    check(errors(space, MATERIAL, HEAT, TIMES, zero, exact), energy, conducted, 1e-4)


@pytest.mark.parametrize("degree", [1, 2])
def test_norm_of_computed_fields(degree):
    """The displacement is a shear, and the temperature is linear in space and between the times."""
    space = Space(unit_square(2), degree)
    x, y = space.nodes.T
    shear, slope = np.array([2, 1, 0]), np.array([0, 3, 1])
    u = np.multiply.outer(shear, np.column_stack([y, 0 * y]))
    zero = (
        lambda x, y, t: (0 * x, 0 * x, 0 * x),
        lambda x, y, t: 0 * x,
        lambda x, y, t: (0 * x, 0 * x),
    )
    # The sum is largest at the second time. The square of a linear function from a to b has the
    # mean (a^2 + a b + b^2) / 3.
    energy = MU * 1**2 + CAPACITY / REFERENCE * 3**2 / 3
    conducted = CONDUCTIVITY / REFERENCE * (0.5 * 3**2 / 3 + 1.5 * (3**2 + 3 + 1) / 3)
    found = errors(space, MATERIAL, HEAT, TIMES, (u, np.multiply.outer(slope, x)), zero)
    check(found, energy, conducted, 1e-12)
