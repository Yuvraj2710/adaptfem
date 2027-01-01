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
    part is 2 times the area 1/2. The edges on the boundary do not count.
    """
    mesh = Mesh([(0, 0), (1, 0), (1, 1), (0, 1)], [(0, 1, 2), (0, 2, 3)])
    u = np.array([0, 1, 0, 0])
    assert estimate(Space(mesh, 1), u, lambda x, y: 1) == pytest.approx([3, 3], rel=1e-12)


def slow_estimate(space, u, source, flux, flux_edges):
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
    return squares


@pytest.mark.parametrize("degree", [1, 2])
def test_indicators_against_a_slow_sum(degree):
    space = Space(unit_square(3, jitter=0.25, seed=1), degree)
    u = np.random.default_rng(0).uniform(-1, 1, len(space.nodes))
    top = space.mesh.boundary_edges_where(lambda x, y: y == 1)
    arguments = space, u, lambda x, y: 30 * x * y, lambda x, y: 4 * x - y, top
    assert estimate(*arguments) == pytest.approx(slow_estimate(*arguments), rel=1e-10)
