"""Matrices, load vectors and error indicators against scikit-fem on the same mesh."""

import numpy as np
import pytest
import skfem
from scipy.spatial import KDTree
from skfem.helpers import div, dot, grad
from skfem.models.elasticity import linear_elasticity

from adaptfem import elasticity
from adaptfem.assembly import boundary_load, load, mass, stiffness
from adaptfem.estimator import estimate
from adaptfem.lagrange import Space
from adaptfem.mesh import unit_square

ELEMENTS = {1: skfem.ElementTriP1(), 2: skfem.ElementTriP2()}


@pytest.fixture(params=[1, 2])
def spaces(request):
    """Our space, theirs, and for each of our nodes the number that scikit-fem gives it."""
    mesh = unit_square(8, jitter=0.25, seed=1)
    ours = Space(mesh, request.param)
    their_mesh = skfem.MeshTri(mesh.points.T, mesh.triangles.T)
    theirs = skfem.Basis(their_mesh, ELEMENTS[request.param], intorder=8)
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


def test_error_indicators_agree(spaces):
    def source(x, y):
        return 1 + 30 * x * y

    ours, theirs, numbers = spaces
    u = np.random.default_rng(0).uniform(-1, 1, theirs.N)
    mesh, options = theirs.mesh, {"intorder": 8}
    lengths = np.linalg.norm(mesh.p[:, mesh.facets[0]] - mesh.p[:, mesh.facets[1]], axis=0)

    # Their P2 functions have no second derivatives. Their gradient is a discontinuous linear
    # function, which has a divergence.
    linear = skfem.ElementVector(skfem.ElementDG(skfem.ElementTriP1()))
    gradients = skfem.Basis(mesh, linear, **options)
    gradient = gradients.interpolate(gradients.project(grad(theirs.interpolate(u))))
    residual = skfem.Functional(lambda w: (source(*w.x) + div(w["gradient"])) ** 2)
    expected = lengths[mesh.t2f].max(axis=0) ** 2 * residual.elemental(gradients, gradient=gradient)

    first, second = (
        skfem.InteriorFacetBasis(mesh, theirs.elem, side=side, **options) for side in (0, 1)
    )
    jump = skfem.Functional(lambda w: dot(grad(w["first"]) - grad(w["second"]), w.n) ** 2)
    squares = np.zeros(len(lengths))
    squares[first.find] = jump.elemental(
        first, first=first.interpolate(u), second=second.interpolate(u)
    )
    expected += (lengths * squares)[mesh.t2f].sum(axis=0) / 2

    # On the boundary the normal turned by a right angle is the direction of the edge.
    sides = skfem.FacetBasis(mesh, theirs.elem, **options)
    gap = skfem.Functional(
        lambda w: (
            (
                (3 * w.x[0] ** 2 * w.x[1] - w["u"].grad[0]) * w.n[1]
                - (w.x[0] ** 3 - w["u"].grad[1]) * w.n[0]
            )
            ** 2
        )
    )
    squares = np.zeros(len(lengths))
    squares[sides.find] = gap.elemental(sides, u=sides.interpolate(u))
    expected += (lengths * squares)[mesh.t2f].sum(axis=0)
    indicators = estimate(ours, u[numbers], source, lambda x, y: x**3 * y)
    assert indicators == pytest.approx(expected, rel=1e-12)
