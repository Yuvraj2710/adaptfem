import numpy as np
import pytest

from adaptfem.estimator import estimate, estimate_elastic, estimate_thermoelastic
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


def monomials(x, y):
    return np.stack([0 * x + 1, x, y, x * x, x * y, y * y])


def coefficients_of(space, u):
    """The coefficients of the monomials in u, for every triangle."""
    nodes = monomials(*np.moveaxis(space.nodes[space.triangle_nodes], 2, 0))
    count, a = nodes.shape[2], np.zeros(nodes.shape[:2])
    values = u[space.triangle_nodes][:, :, None]
    a[:count] = np.linalg.solve(np.moveaxis(nodes[:count], 0, 2), values)[:, :, 0].T
    return a


def slopes_of(space, u):
    """The coefficients of 1, x and y in the derivatives of u along x and y, for every triangle."""
    a = coefficients_of(space, u)
    return np.array([(a[1], 2 * a[3], a[4]), (a[2], a[4], 2 * a[5])])


def slow_fit(space, u):
    """The best approximation of u with one degree less, for one triangle after the other.

    Returns its coefficients of 1, x and y, and the squared L2 norm of the rest.
    """
    points, weights = triangle_rule(10)
    count = 2 * space.degree - 1
    fits, rests = np.zeros((3, len(space.mesh.triangles))), []
    for t, a in enumerate(coefficients_of(space, u).T):
        terms = monomials(*space.mesh.map(points)[t].T) * np.sqrt(2 * space.mesh.areas[t] * weights)
        fits[:count, t] = np.linalg.lstsq(terms[:count].T, a @ terms)[0]
        rests.append(np.sum((a @ terms - fits[:count, t] @ terms[:count]) ** 2))
    return fits, np.array(rests)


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
@pytest.mark.parametrize("heated", [False, True])
def test_elastic_indicators_against_a_slow_sum(degree, heated):
    """Here each direction has its own side with a given traction.

    With a temperature the area of the domain counts, so it is 4 and not 1.
    """
    square, random = unit_square(3, jitter=0.25, seed=1), np.random.default_rng(0)
    space = Space(Mesh(2 * square.points, square.triangles), degree)
    u = random.uniform(-1, 1, space.nodes.shape)
    sides = [
        space.mesh.boundary_edges_where(lambda x, y: y == 2),
        space.mesh.boundary_edges_where(lambda x, y: x == 2),
    ]
    lam, mu, beta = 5.0, 2.0, 3.0

    def force(x, y):
        return 30 * x * y, x - 20 * y

    def traction(x, y):
        return 4 * x - y, 7 * x * y

    def displacement(x, y):
        return x**3, x * y**2

    data = force, displacement, traction, sides
    slopes = np.array([slopes_of(space, u[:, c]) for c in (0, 1)])
    stresses = mu * (slopes + slopes.swapaxes(0, 1))
    stresses[[0, 1], [0, 1]] += lam * (slopes[0, 0] + slopes[1, 1])
    if heated:
        temperature = random.uniform(-1, 1, len(space.nodes))
        others = random.uniform(0, 1, len(space.mesh.triangles))
        indicators = estimate_thermoelastic(
            space, u, (lam, mu, beta), temperature, *data, temperature_indicators=others
        )
        fits, rests = slow_fit(space, temperature)
        stresses[[0, 1], [0, 1]] -= beta * fits
        expected = beta**2 / (lam + mu) * (rests + 4 * others)
    else:
        indicators, expected = estimate_elastic(space, u, (lam, mu), *data), 0

    gradients = (lambda x, y: (3 * x**2, 0 * y)), (lambda x, y: (y**2, 2 * x * y))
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
    assert indicators == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("degree", [1, 2])
def test_estimates_do_not_depend_on_the_unit_of_length(degree):
    """The same heated body in two units. The energy per thickness is a force, without a length.

    A wrong power of the size of a triangle or of the domain would show here.
    """

    def indicators(unit):
        square, random = unit_square(3, jitter=0.25, seed=1), np.random.default_rng(0)
        space = Space(Mesh(unit * square.points, square.triangles), degree)
        temperature, *u = random.uniform(-1, 1, (3, len(space.nodes)))
        top = space.mesh.boundary_edges_where(lambda x, y: y == unit)

        def converted(function, power):
            """The same function in the other unit. Its values contain this power of a length."""
            return lambda x, y: np.multiply(function(x / unit, y / unit), unit**power)

        source = converted(lambda x, y: 30 * x * y, -2)
        wall = converted(lambda x, y: x**3 * y, 0)
        flux = converted(lambda x, y: 4 * x - y, -1)
        others = estimate(space, temperature, source, wall, flux, top)
        force = converted(lambda x, y: (30 * x * y, x - 20 * y), -3)
        displacement = converted(lambda x, y: (x**3, x * y**2), 1)
        traction = converted(lambda x, y: (4 * x - y, 7 * x * y), -2)
        material = np.array([5, 2, 3]) / unit**2
        data = material, temperature, force, displacement, traction, (top, top)
        return estimate_thermoelastic(
            space, unit * np.transpose(u), *data, temperature_indicators=others
        )

    assert indicators(1000) == pytest.approx(indicators(1), rel=1e-10)
