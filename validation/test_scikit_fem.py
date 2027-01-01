"""Matrices, load vectors and error indicators against scikit-fem on the same mesh."""

import numpy as np
import pytest
import skfem
from scipy.spatial import KDTree
from skfem.helpers import div, dot, grad
from skfem.models.elasticity import linear_elasticity

from adaptfem import elasticity
from adaptfem.assembly import boundary_load, load, mass, pressure_load, stiffness
from adaptfem.estimator import estimate, estimate_elastic
from adaptfem.lagrange import Space
from adaptfem.mesh import bisect, unit_square

ELEMENTS = {1: skfem.ElementTriP1(), 2: skfem.ElementTriP2()}


def refined_at_a_corner():
    """A mesh with small triangles at the point (0, 0), like those that the adaptive loop makes."""
    mesh = unit_square(4, jitter=0.25, seed=1)
    for _ in range(8):
        at_corner = np.all(mesh.points[mesh.triangles] == 0, axis=2).any(axis=1)
        mesh = bisect(mesh, at_corner)
    return mesh


MESHES = {"moved points": unit_square(8, jitter=0.25, seed=1), "refined": refined_at_a_corner()}


@pytest.fixture(params=[(name, degree) for name in MESHES for degree in (1, 2)], ids=str)
def spaces(request):
    """Our space, theirs, and for each of our nodes the number that scikit-fem gives it."""
    name, degree = request.param
    ours = Space(MESHES[name], degree)
    their_mesh = skfem.MeshTri(ours.mesh.points.T, ours.mesh.triangles.T)
    theirs = skfem.Basis(their_mesh, ELEMENTS[degree], intorder=8)
    distance, numbers = KDTree(theirs.doflocs.T).query(ours.nodes)
    assert distance.max() < 1e-14 and len(np.unique(numbers)) == theirs.N == len(ours.nodes)
    return ours, theirs, numbers


def relative_difference(ours, theirs):
    return abs(ours - theirs).max() / abs(theirs).max()


@pytest.mark.parametrize(
    ("assemble", "integrand"),
    [(stiffness, lambda u, v, w: dot(grad(u), grad(v))), (mass, lambda u, v, w: u * v)],
    ids=["stiffness", "mass"],
)
def test_matrices_agree(spaces, assemble, integrand):
    ours, theirs, numbers = spaces
    expected = skfem.BilinearForm(integrand).assemble(theirs)[numbers][:, numbers]
    assert relative_difference(assemble(ours), expected) < 1e-12


def test_elastic_stiffness_matrices_agree(spaces):
    ours, theirs, numbers = spaces
    material = elasticity.plane_strain(200, 0.3)
    vectors = skfem.Basis(theirs.mesh, skfem.ElementVector(theirs.elem), intorder=8)
    # For each direction, this lists the unknowns in the order of the element with one component.
    order = np.column_stack(vectors.split_indices())[numbers].ravel()
    expected = linear_elasticity(*material).assemble(vectors)[order][:, order]
    assert relative_difference(elasticity.stiffness(ours, material), expected) < 1e-12


def test_loads_of_a_polynomial_source_agree(spaces):
    def source(x, y):
        return 1 + x * y**2 - 3 * x**3

    ours, theirs, numbers = spaces
    form = skfem.LinearForm(lambda v, w: source(*w.x) * v)
    assert relative_difference(load(ours, source), form.assemble(theirs)[numbers]) < 1e-12


def test_loads_of_a_polynomial_flux_agree(spaces):
    def flux(x, y):
        return 2 - x**2 * y + 3 * y**3

    ours, theirs, numbers = spaces
    edges = ours.mesh.boundary_edges_where(lambda x, y: (x == 1) | (y == 0))
    sides = theirs.mesh.facets_satisfying(lambda x: np.isclose(x[0], 1) | np.isclose(x[1], 0), True)
    form = skfem.LinearForm(lambda v, w: flux(*w.x) * v)
    expected = form.assemble(skfem.FacetBasis(theirs.mesh, theirs.elem, facets=sides, intorder=8))
    assert relative_difference(boundary_load(ours, flux, edges), expected[numbers]) < 1e-12


def test_loads_of_a_pressure_agree(spaces):
    ours, theirs, numbers = spaces
    pressure = np.random.default_rng(0).uniform(-1, 1, theirs.N)
    vectors = skfem.Basis(theirs.mesh, skfem.ElementVector(theirs.elem), intorder=8)
    form = skfem.LinearForm(lambda v, w: w["pressure"] * div(v))
    expected = form.assemble(vectors, pressure=theirs.interpolate(pressure))
    order = np.column_stack(vectors.split_indices())[numbers]
    assert relative_difference(pressure_load(ours, pressure[numbers]), expected[order]) < 1e-12


def their_terms(theirs, u, field, source, flux, gap, flux_sides):
    """Both parts of the error indicators for the equation -div(field) = source.

    u lists the nodal values of the unknown functions. field(slopes) is computed from the list of
    their gradients. gap(slopes, x, y) is the error of the gradient that belongs to the boundary
    values. It is the second part, and counts along all sides except flux_sides, which have a given
    flux.
    """
    mesh, options = theirs.mesh, {"intorder": 8}
    lengths = np.linalg.norm(mesh.p[:, mesh.facets[0]] - mesh.p[:, mesh.facets[1]], axis=0)

    def slopes(basis):
        return [grad(basis.interpolate(values)) for values in u]

    # Their P2 functions have no second derivatives. But the field is a discontinuous linear
    # function, and as such it has a divergence.
    linear = skfem.ElementVector(skfem.ElementDG(skfem.ElementTriP1()))
    fields = skfem.Basis(mesh, linear, **options)
    projected = fields.interpolate(fields.project(field(slopes(theirs))))
    residual = skfem.Functional(lambda w: (source(*w.x) + div(w["field"])) ** 2)
    inside = lengths[mesh.t2f].max(axis=0) ** 2 * residual.elemental(fields, field=projected)

    squares = np.zeros(len(lengths))
    first, second = (
        skfem.InteriorFacetBasis(mesh, theirs.elem, side=side, **options) for side in (0, 1)
    )
    jump = field(slopes(first)) - field(slopes(second))
    form = skfem.Functional(lambda w: dot(w["jump"], w.n) ** 2)
    squares[first.find] = form.elemental(first, jump=jump) / 2

    sides = skfem.FacetBasis(mesh, theirs.elem, facets=flux_sides, **options)
    form = skfem.Functional(lambda w: (flux(*w.x) - dot(w["field"], w.n)) ** 2)
    squares[flux_sides] = form.elemental(sides, field=field(slopes(sides)))
    residuals = inside + (lengths * squares)[mesh.t2f].sum(axis=0)

    squares = np.zeros(len(lengths))
    others = np.setdiff1d(mesh.boundary_facets(), flux_sides)
    sides = skfem.FacetBasis(mesh, theirs.elem, facets=others, **options)
    # On the boundary the normal turned by a right angle is the direction of the edge.
    form = skfem.Functional(lambda w: (w["gap"][0] * w.n[1] - w["gap"][1] * w.n[0]) ** 2)
    gaps = gap(slopes(sides), *sides.global_coordinates())
    squares[others] = form.elemental(sides, gap=gaps)
    return residuals, (lengths * squares)[mesh.t2f].sum(axis=0)


def side_where(mesh, axis):
    """The facets on the side x = 1 or y = 1."""
    return mesh.facets_satisfying(lambda x: np.isclose(x[axis], 1), boundaries_only=True)


def test_error_indicators_agree(spaces):
    def source(x, y):
        return 1 + 30 * x * y

    def flux(x, y):
        return 4 * x - y

    def gap(slopes, x, y):
        return np.stack([3 * x**2 * y, x**3]) - slopes[0]

    ours, theirs, numbers = spaces
    u = np.random.default_rng(0).uniform(-1, 1, theirs.N)
    residuals, gaps = their_terms(
        theirs, [u], lambda slopes: slopes[0], source, flux, gap, side_where(theirs.mesh, 1)
    )
    top = ours.mesh.boundary_edges_where(lambda x, y: y == 1)
    indicators = estimate(ours, u[numbers], source, lambda x, y: x**3 * y, flux, top)
    assert indicators == pytest.approx(residuals + gaps, rel=1e-12)


def test_elastic_error_indicators_agree(spaces):
    """The traction along x is given on the side y = 1, and the one along y on the side x = 1."""
    material = lam, mu = elasticity.plane_strain(200, 0.3)

    def force(x, y):
        return 30 * x * y, x - 20 * y

    def traction(x, y):
        return 4 * x - y, 7 * x * y

    def displacement(x, y):
        return x**3 * y, x * y**2

    def gradient(x, y):
        return np.array([(3 * x**2 * y, x**3), (y**2, 2 * x * y)])

    def stress(slopes):
        slopes = np.array(slopes)
        stress = mu * (slopes + slopes.swapaxes(0, 1))
        stress[[0, 1], [0, 1]] += lam * (slopes[0, 0] + slopes[1, 1])
        return stress

    ours, theirs, numbers = spaces
    u = np.random.default_rng(0).uniform(-1, 1, (2, theirs.N))
    expected = 0
    for c in (0, 1):
        residuals, gaps = their_terms(
            theirs,
            u,
            lambda slopes, c=c: stress(slopes)[c],
            lambda x, y, c=c: force(x, y)[c],
            lambda x, y, c=c: traction(x, y)[c],
            lambda slopes, x, y, c=c: gradient(x, y)[c] - slopes[c],
            side_where(theirs.mesh, 1 - c),
        )
        expected = expected + residuals / (2 * mu) + 2 * (lam + mu) * gaps
    edges = [
        ours.mesh.boundary_edges_where(lambda x, y: y == 1),
        ours.mesh.boundary_edges_where(lambda x, y: x == 1),
    ]
    indicators = estimate_elastic(
        ours, u[:, numbers].T, material, force, displacement, traction, edges
    )
    assert indicators == pytest.approx(expected, rel=1e-12)
