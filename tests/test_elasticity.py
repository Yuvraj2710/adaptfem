import numpy as np
import pytest

from adaptfem.elasticity import (
    plane_strain,
    plane_stress,
    rigid_motions,
    solve,
    stiffness,
    stress,
)
from adaptfem.estimator import estimate_elastic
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
    matrix, motions = stiffness(space, MATERIALS["strain"]).toarray(), rigid_motions(space)
    assert np.linalg.matrix_rank(motions) == 3
    assert np.allclose(matrix @ motions, 0, atol=1e-11)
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


SIDES = {
    "displacement": (lambda x, y: x < 0, lambda x, y: x < 0),
    "traction on the right": (lambda x, y: x == 1, lambda x, y: x == 1),
    "displacement only on the left": (lambda x, y: x > 0, lambda x, y: x > 0),
    "symmetry on the left and at the bottom": (lambda x, y: x > 0, lambda x, y: y > 0),
}


@pytest.mark.parametrize("sides", SIDES.values(), ids=SIDES.keys())
@pytest.mark.parametrize("case", MATERIALS)
@pytest.mark.parametrize("degree", [1, 2])
def test_patch(degree, case, sides):
    """On any mesh, P1 has to reproduce a linear and P2 a quadratic displacement.

    The estimated error of these solutions is then zero.
    """
    q, (lam, mu) = degree - 1, MATERIALS[case]  # q switches the quadratic terms on

    def exact(x, y):
        return (
            1 + 2 * x - 3 * y + q * (x**2 - x * y + 2 * y**2),
            x + 4 * y - 2 + q * (3 * x**2 + x * y - y**2),
        )

    def traction(x, y):
        dilation = 6 + q * (3 * x - 3 * y)
        stress_x = lam * dilation + 2 * mu * (2 + q * (2 * x - y))
        stress_y = lam * dilation + 2 * mu * (4 + q * (x - 2 * y))
        shear = mu * (-2 + q * (5 * x + 5 * y))
        on = [x == 0, x == 1, y == 0, y == 1]
        return (
            np.select(on, [-stress_x, stress_x, -shear, shear]),
            np.select(on, [-shear, shear, -stress_y, stress_y]),
        )

    def force(x, y):
        return -q * (6 * mu + 3 * (lam + mu)), -q * (4 * mu - 3 * (lam + mu))

    edges = [MESH.boundary_edges_where(side) for side in sides]
    space = Space(MESH, degree)
    u = solve(space, (lam, mu), force, exact, traction, edges)
    assert np.allclose(u, np.column_stack(exact(*space.nodes.T)), rtol=0, atol=1e-12)
    indicators = estimate_elastic(space, u, (lam, mu), force, exact, traction, edges)
    assert np.allclose(indicators, 0, atol=1e-20)


@pytest.mark.parametrize(
    ("free_along_x", "free_along_y"),
    [
        (lambda x, y: x >= 0, lambda x, y: x >= 0),
        (lambda x, y: x >= 0, lambda x, y: y > 0),
        (lambda x, y: x > 0, lambda x, y: x >= 0),
        (lambda x, y: y > 0, lambda x, y: x > 0),
    ],
    ids=[
        "all motions",
        "a translation along x",
        "a translation along y",
        "a rotation around (0, 0)",
    ],
)
def test_conditions_that_allow_a_rigid_motion_are_rejected(free_along_x, free_along_y):
    def zero(x, y):
        return 0, 0

    edges = [MESH.boundary_edges_where(side) for side in (free_along_x, free_along_y)]
    with pytest.raises(ValueError, match="the body can still move"):
        solve(Space(MESH, 1), MATERIALS["strain"], zero, zero, zero, edges)
