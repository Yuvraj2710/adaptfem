import numpy as np
import pytest

from adaptfem.estimator import estimate
from adaptfem.lagrange import Space
from adaptfem.mesh import Mesh, unit_square
from adaptfem.quadrature import interval_rule, triangle_rule


def test_indicators_worked_out_by_hand():
    """One nodal value of 1 on the unit square, which is cut from (0, 0) to (1, 1).

    The solution is x - y below the diagonal and 0 above it. Its normal derivative jumps by sqrt(2)
    on the diagonal, and half of sqrt(2) times the squared norm is 2. With the source 1, the inner
    part is 2 times the area 1/2. The boundary value x^2 (1 - y)^2 exceeds the solution by x^2 - x
    on the bottom side and by y^2 - y on the right side. The derivatives of both have the squared
    norm 1/3, and both sides belong to the first triangle.
    """
    mesh = Mesh([(0, 0), (1, 0), (1, 1), (0, 1)], [(0, 1, 2), (0, 2, 3)])
    u = np.array([0, 1, 0, 0])
    indicators = estimate(Space(mesh, 1), u, lambda x, y: 1, lambda x, y: x**2 * (1 - y) ** 2)
    assert indicators == pytest.approx([3 + 2 / 3, 3], rel=1e-12)


def slow_estimate(space, u, source, boundary_gradient, flux, flux_edges):
    """The same definition edge by edge, with the solution as a polynomial in x and y."""
    mesh = space.mesh
    x, y = np.moveaxis(space.nodes[space.triangle_nodes], 2, 0)
    monomials = np.stack([0 * x + 1, x, y, x * x, x * y, y * y], axis=2)[:, :, : x.shape[1]]
    a = np.zeros((6, len(mesh.triangles)))
    a[: x.shape[1]] = np.linalg.solve(monomials, u[space.triangle_nodes][:, :, None])[:, :, 0].T

    points, weights = triangle_rule(10)
    residuals = source(*np.moveaxis(mesh.map(points), 2, 0)) + 2 * (a[3] + a[5])[:, None]
    corners = mesh.points[mesh.triangles]
    diameters = [max(np.linalg.norm(p - q) for p in c for q in c) for c in corners]
    squares = np.square(diameters) * 2 * mesh.areas * (residuals**2 @ weights)

    points, weights = interval_rule(10)
    for edge, (start, end) in enumerate(mesh.points[mesh.edges]):
        x, y = (start + np.outer(points, end - start)).T
        length = np.linalg.norm(end - start)
        owners = [t for t in mesh.edge_triangles[edge] if t >= 0]
        outflow = 0
        for t in owners:
            normal = np.array([end[1] - start[1], start[0] - end[0]]) / length
            normal *= np.sign(normal @ (start - corners[t].mean(axis=0)))
            slope_x = a[1, t] + 2 * a[3, t] * x + a[4, t] * y
            slope_y = a[2, t] + a[4, t] * x + 2 * a[5, t] * y
            outflow = outflow + normal[0] * slope_x + normal[1] * slope_y
        if edge in flux_edges:
            squares[owners] += length * (length * weights @ (flux(x, y) - outflow) ** 2)
        elif len(owners) == 2:
            squares[owners] += length * (length * weights @ outflow**2) / 2
        else:
            given_x, given_y = boundary_gradient(x, y)
            tangent = (end - start) / length
            along = tangent[0] * (given_x - slope_x) + tangent[1] * (given_y - slope_y)
            squares[owners] += length * (length * weights @ along**2)
    return squares


@pytest.mark.parametrize("degree", [1, 2])
def test_indicators_against_a_slow_sum(degree):
    space, k = Space(unit_square(3, jitter=0.25, seed=1), degree), degree
    u = np.random.default_rng(0).uniform(-1, 1, len(space.nodes))
    top = space.mesh.boundary_edges_where(lambda x, y: y == 1)

    def source(x, y):
        return 30 * x * y

    def flux(x, y):
        return 4 * x - y

    # The estimator only gets the values, and still has to know the derivative for degree k + 2.
    def boundary_value(x, y):
        return x ** (k + 2) - 3 * x * y ** (k + 1)

    def boundary_gradient(x, y):
        return (k + 2) * x ** (k + 1) - 3 * y ** (k + 1), -3 * (k + 1) * x * y**k

    expected = slow_estimate(space, u, source, boundary_gradient, flux, top)
    assert estimate(space, u, source, boundary_value, flux, top) == pytest.approx(
        expected, rel=1e-10
    )
