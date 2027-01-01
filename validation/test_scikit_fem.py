"""Matrices and load vectors against scikit-fem on the same mesh."""

import numpy as np
import pytest
import skfem
from scipy.spatial import KDTree
from skfem.helpers import dot, grad

from adaptfem.assembly import load, mass, stiffness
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


def test_loads_of_a_polynomial_source_agree(spaces):
    def source(x, y):
        return 1 + x * y**2 - 3 * x**3

    ours, theirs, numbers = spaces
    form = skfem.LinearForm(lambda v, w: source(*w.x) * v)
    assert relative_difference(load(ours, source), form.assemble(theirs)[numbers]) < 1e-12
