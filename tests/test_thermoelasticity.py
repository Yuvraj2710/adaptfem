import numpy as np
import pytest

from adaptfem.lagrange import Space
from adaptfem.mesh import unit_square
from adaptfem.quadrature import triangle_rule
from adaptfem.thermoelasticity import plane_strain, plane_stress, solve, stress

YOUNG, POISSON, EXPANSION = 200.0, 0.3, 0.1
MATERIALS = {
    "strain": plane_strain(YOUNG, POISSON, EXPANSION),
    "stress": plane_stress(YOUNG, POISSON, EXPANSION),
}
MESH = unit_square(3, jitter=0.25, seed=1)
POINTS = np.array([(0.2, 0.3), (0.6, 0.1)])


@pytest.mark.parametrize("case", MATERIALS)
def test_stress_satisfies_the_law_of_hooke_in_three_dimensions(case):
    """The strain is that of the stress plus the same thermal strain in every direction."""
    slopes, temperature = np.array([(0.2, -0.3), (0.7, 0.5)]), 4.0
    u, temperatures = MESH.points @ slopes.T, np.full(len(MESH.points), temperature)
    sigma = np.zeros((3, 3))
    sigma[:2, :2] = stress(Space(MESH, 1), u, MATERIALS[case], temperatures, POINTS)[0, 0]
    if case == "strain":
        sigma[2, 2] = POISSON * np.trace(sigma) - YOUNG * EXPANSION * temperature
    elastic = ((1 + POISSON) * sigma - POISSON * np.trace(sigma) * np.eye(3)) / YOUNG
    strain = elastic + EXPANSION * temperature * np.eye(3)
    assert np.allclose(strain[:2, :2], (slopes + slopes.T) / 2, rtol=0, atol=1e-14)
    if case == "strain":
        assert strain[2, 2] == pytest.approx(0, abs=1e-14)


@pytest.mark.parametrize("case", MATERIALS)
@pytest.mark.parametrize("degree", [1, 2])
def test_patch(degree, case):
    """On any mesh, a displacement at a temperature is reproduced if the space contains both.

    The stress is then the best approximation of the exact one by polynomials with the degree of the
    strain. Along x the displacement is given on the left side and along y at the bottom. Elsewhere
    the traction is given.
    """
    q, (lam, mu, beta) = degree - 1, MATERIALS[case]  # q switches the quadratic terms on

    def temperature(x, y):
        return 3 + x - 2 * y + q * (x**2 - 3 * x * y)

    def exact(x, y):
        return 2 * x + y + q * (x**2 + y**2), x + 3 * y + q * x * y

    def exact_stress(x, y):
        normal = lam * (5 + 3 * q * x) - beta * temperature(x, y)
        shear = mu * (2 + 3 * q * y)
        return normal + 4 * mu * (1 + q * x), normal + 2 * mu * (3 + q * x), shear

    def force(x, y):
        heat = 1 + q * (2 * x - 3 * y), -2 - 3 * q * x
        return beta * heat[0] - q * (3 * lam + 7 * mu), beta * heat[1]

    def traction(x, y):
        xx, yy, xy = exact_stress(x, y)
        normal_x, normal_y = 1.0 * (x == 1) - (x == 0), 1.0 * (y == 1) - (y == 0)
        return normal_x * xx + normal_y * xy, normal_x * xy + normal_y * yy

    given = MESH.boundary_edges_where
    edges = given(lambda x, y: x > 0), given(lambda x, y: y > 0)
    space = Space(MESH, degree)
    heat = temperature(*space.nodes.T)
    u = solve(space, MATERIALS[case], heat, force, exact, traction, edges)
    assert np.allclose(u, np.column_stack(exact(*space.nodes.T)), rtol=0, atol=1e-12)

    points, weights = triangle_rule(2 * degree)
    lower = np.column_stack([np.ones(len(points)), points])[:, : 1 + 2 * q]
    computed = stress(space, u, MATERIALS[case], heat, points)
    fit = np.einsum("pq,tqij->tpij", lower @ np.linalg.pinv(lower), computed)
    assert np.allclose(computed, fit, rtol=0, atol=1e-10)
    xx, yy, xy = exact_stress(*np.moveaxis(MESH.map(points), 2, 0))
    errors = computed - np.moveaxis([[xx, xy], [xy, yy]], (0, 1), (2, 3))
    assert np.allclose(np.einsum("tqij,ql,q->tlij", errors, lower, weights), 0, atol=1e-10)
    some = stress(space, u, MATERIALS[case], heat, points, slice(3, 5))
    assert np.allclose(some, computed[3:5], rtol=0, atol=1e-10)


@pytest.mark.parametrize(
    ("case", "strain"), [("strain", (1 + POISSON) * EXPANSION), ("stress", EXPANSION)]
)
@pytest.mark.parametrize("degree", [1, 2])
def test_free_expansion(degree, case, strain):
    """A body whose supports do not hinder the expansion has no stress.

    The temperature is constant for P1 and linear for P2. In plane strain the body expands more in
    the plane, because it cannot expand normal to it.
    """

    def exact(x, y):
        if degree == 1:
            return strain * x, strain * y
        return strain * (x**2 - y**2) / 2, strain * x * y

    def zero(x, y):
        return 0, 0

    space = Space(MESH, degree)
    temperature = space.nodes[:, 0] ** (degree - 1)
    free = MESH.boundary_edges_where(lambda x, y: x > 0)
    u = solve(space, MATERIALS[case], temperature, zero, exact, zero, (free, free))
    assert np.allclose(u, np.column_stack(exact(*space.nodes.T)), rtol=0, atol=1e-14)
    computed = stress(space, u, MATERIALS[case], temperature, POINTS)
    assert np.allclose(computed, 0, atol=1e-11)
