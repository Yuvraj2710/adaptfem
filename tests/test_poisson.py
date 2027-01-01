import numpy as np
import pytest

from adaptfem.estimator import estimate
from adaptfem.lagrange import Space
from adaptfem.mesh import unit_square
from adaptfem.poisson import solve

MESH = unit_square(4, jitter=0.25, seed=1)
SIDES = {
    "no side": lambda x, y: 0 * x > 0,
    "right side": lambda x, y: x == 1,
    "all but the left side": lambda x, y: x > 0,
}


@pytest.mark.parametrize("side", SIDES.values(), ids=SIDES.keys())
@pytest.mark.parametrize("degree", [1, 2])
def test_patch(degree, side):
    """On any mesh, P1 has to reproduce a linear and P2 a quadratic solution, with no error left."""
    q = degree - 1  # switches the quadratic terms on

    def exact(x, y):
        return 1 + 2 * x - 3 * y + q * (x**2 - 2 * x * y + 3 * y**2)

    def flux(x, y):
        slope_x, slope_y = 2 + q * (2 * x - 2 * y), -3 + q * (-2 * x + 6 * y)
        return np.select([x == 0, x == 1, y == 0, y == 1], [-slope_x, slope_x, -slope_y, slope_y])

    def source(x, y):
        return -8 * q

    space, flux_edges = Space(MESH, degree), MESH.boundary_edges_where(side)
    u = solve(space, source, exact, flux, flux_edges)
    assert np.allclose(u, exact(*space.nodes.T), rtol=0, atol=1e-12)
    assert np.allclose(estimate(space, u, source, exact, flux, flux_edges), 0, atol=1e-20)


def test_mesh_without_free_nodes():
    # The first mesh of an adaptive run can have all its vertices on the boundary.
    space = Space(unit_square(1), 1)
    u = solve(space, lambda x, y: 1, lambda x, y: x + y)
    assert np.array_equal(u, space.nodes.sum(axis=1))


def test_edges_listed_twice_count_once():
    space, right = Space(MESH, 1), MESH.boundary_edges_where(lambda x, y: x == 1)
    once, twice = (
        solve(space, lambda x, y: 0, lambda x, y: 0 * x, lambda x, y: 1, edges)
        for edges in (right, np.tile(right, 2))
    )
    assert np.array_equal(once, twice)


def test_pure_neumann_problem_is_rejected():
    with pytest.raises(ValueError, match="only unique up to a constant"):
        solve(Space(MESH, 1), lambda x, y: 0, None, lambda x, y: 0, MESH.boundary_edges)


def test_flux_on_an_interior_edge_is_rejected():
    interior = np.setdiff1d(np.arange(len(MESH.edges)), MESH.boundary_edges)
    with pytest.raises(ValueError, match="is not on the boundary"):
        solve(Space(MESH, 1), lambda x, y: 0, lambda x, y: 0 * x, lambda x, y: 0, interior[:1])
