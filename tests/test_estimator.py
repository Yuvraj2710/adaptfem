import numpy as np
import pytest

from adaptfem.estimator import estimate, estimate_elastic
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


def slopes_of(space, u):
    """The coefficients of 1, x and y in the derivatives of u along x and y, for every triangle."""
    x, y = np.moveaxis(space.nodes[space.triangle_nodes], 2, 0)
    monomials = np.stack([0 * x + 1, x, y, x * x, x * y, y * y], axis=2)[:, :, : x.shape[1]]
    a = np.zeros((6, len(x)))
    a[: x.shape[1]] = np.linalg.solve(monomials, u[space.triangle_nodes][:, :, None])[:, :, 0].T
    return np.array([(a[1], 2 * a[3], a[4]), (a[2], a[4], 2 * a[5])])


def slow_residual_terms(mesh, field, source, flux, flux_edges):
    """The same definition edge by edge, for a field with the coefficients of 1, x and y."""
    points, weights = triangle_rule(10)
    residuals = source(*np.moveaxis(mesh.map(points), 2, 0)) + (field[0, 1] + field[1, 2])[:, None]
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
            outflow = outflow + normal @ field[:, :, t] @ [0 * x + 1, x, y]
        if edge in flux_edges:
            squares[owners] += length * (length * weights @ (flux(x, y) - outflow) ** 2)
        elif len(owners) == 2:
            squares[owners] += length * (length * weights @ outflow**2) / 2
    return squares


def slow_boundary_terms(mesh, slopes, boundary_gradient, flux_edges):
    points, weights = interval_rule(10)
    squares = np.zeros(len(mesh.triangles))
    for edge in np.setdiff1d(mesh.boundary_edges, flux_edges):
        start, end = mesh.points[mesh.edges[edge]]
        x, y = (start + np.outer(points, end - start)).T
        owner, length = mesh.edge_triangles[edge, 0], np.linalg.norm(end - start)
        gaps = np.array(boundary_gradient(x, y)) - slopes[:, :, owner] @ [0 * x + 1, x, y]
        squares[owner] += length * (length * weights @ ((end - start) / length @ gaps) ** 2)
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

    slopes = slopes_of(space, u)
    expected = slow_residual_terms(space.mesh, slopes, source, flux, top)
    expected += slow_boundary_terms(space.mesh, slopes, boundary_gradient, top)
    assert estimate(space, u, source, boundary_value, flux, top) == pytest.approx(
        expected, rel=1e-10
    )


@pytest.mark.parametrize("degree", [1, 2])
def test_elastic_indicators_against_a_slow_sum(degree):
    """Here each direction has its own side with a given traction."""
    space = Space(unit_square(3, jitter=0.25, seed=1), degree)
    u = np.random.default_rng(0).uniform(-1, 1, space.nodes.shape)
    sides = [
        space.mesh.boundary_edges_where(lambda x, y: y == 1),
        space.mesh.boundary_edges_where(lambda x, y: x == 1),
    ]
    lam, mu = 5.0, 2.0

    def force(x, y):
        return 30 * x * y, x - 20 * y

    def traction(x, y):
        return 4 * x - y, 7 * x * y

    def displacement(x, y):
        return x**3, x * y**2

    gradients = (lambda x, y: (3 * x**2, 0 * y)), (lambda x, y: (y**2, 2 * x * y))
    slopes = np.array([slopes_of(space, u[:, c]) for c in (0, 1)])
    stresses = mu * (slopes + slopes.swapaxes(0, 1))
    stresses[[0, 1], [0, 1]] += lam * (slopes[0, 0] + slopes[1, 1])
    expected = 0
    for c, edges in enumerate(sides):
        residuals = slow_residual_terms(
            space.mesh,
            stresses[c],
            lambda x, y, c=c: force(x, y)[c],
            lambda x, y, c=c: traction(x, y)[c],
            edges,
        )
        gaps = slow_boundary_terms(space.mesh, slopes[c], gradients[c], edges)
        expected = expected + residuals / (2 * mu) + 2 * (lam + mu) * gaps
    indicators = estimate_elastic(space, u, (lam, mu), force, displacement, traction, sides)
    assert indicators == pytest.approx(expected, rel=1e-10)
