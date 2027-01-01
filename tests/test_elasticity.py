import numpy as np
import pytest

from adaptfem.elasticity import plane_strain, plane_stress, stiffness, stress
from adaptfem.lagrange import Space
from adaptfem.mesh import unit_square

YOUNG, POISSON = 200.0, 0.3
MATERIALS = {"strain": plane_strain(YOUNG, POISSON), "stress": plane_stress(YOUNG, POISSON)}
MESH = unit_square(3, jitter=0.25, seed=1)


@pytest.mark.parametrize("case", MATERIALS)
def test_stress_satisfies_the_law_of_hooke_in_three_dimensions(case):
    """Young's modulus and Poisson's ratio are defined by the strain that a stress causes."""
    slopes = np.array([(0.2, -0.3), (0.7, 0.5)])
    u = MESH.points @ slopes.T
    sigma = np.zeros((3, 3))
    sigma[:2, :2] = stress(Space(MESH, 1), u, MATERIALS[case], np.array([(0.2, 0.3)]))[0, 0]
    if case == "strain":
        # Nothing stretches normal to the plane, and this takes a stress in that direction.
        sigma[2, 2] = POISSON * (sigma[0, 0] + sigma[1, 1])
    strain = ((1 + POISSON) * sigma - POISSON * np.trace(sigma) * np.eye(3)) / YOUNG
    assert np.allclose(strain[:2, :2], (slopes + slopes.T) / 2, rtol=0, atol=1e-14)


@pytest.mark.parametrize("degree", [1, 2])
def test_only_rigid_motions_have_no_energy(degree):
    space = Space(MESH, degree)
    x, y = space.nodes.T
    matrix = stiffness(space, MATERIALS["strain"]).toarray()
    for motion in ((0 * x + 1, 0 * y), (0 * x, 0 * y + 1), (-y, x)):
        assert np.allclose(matrix @ np.column_stack(motion).ravel(), 0, atol=1e-11)
    energies = np.linalg.eigvalsh(matrix)
    assert np.allclose(energies[:3], 0, atol=1e-11)
    assert energies[3] > 1


def test_energy_of_a_linear_displacement():
    """The strain of (2x - 3y, x + 4y) is ((2, -1), (-1, 4)), with the trace 6 and the square 22."""
    x, y = MESH.points.T
    u = np.column_stack([2 * x - 3 * y, x + 4 * y]).ravel()
    for lam, mu in MATERIALS.values():
        energy = u @ (stiffness(Space(MESH, 1), (lam, mu)) @ u)
        assert energy == pytest.approx(36 * lam + 2 * 22 * mu, rel=1e-12)


def test_energy_of_a_quadratic_displacement():
    """The strain of (x^2, xy) is ((2x, y/2), (y/2, x)), with the trace 3x."""
    space = Space(MESH, 2)
    x, y = space.nodes.T
    u = np.column_stack([x**2, x * y]).ravel()
    for lam, mu in MATERIALS.values():
        energy = u @ (stiffness(space, (lam, mu)) @ u)
        # The squares of 3x, and of the strain with 5 x^2 + y^2 / 2, integrate to 3 and 11/6.
        assert energy == pytest.approx(3 * lam + 2 * 11 / 6 * mu, rel=1e-12)
