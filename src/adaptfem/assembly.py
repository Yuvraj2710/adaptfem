"""Assembly of matrices and load vectors, for all triangles at once."""

import numpy as np
from scipy import sparse

from adaptfem.lagrange import basis
from adaptfem.quadrature import triangle_rule


def stiffness(space):
    """The sparse matrix of the integrals of grad(phi_i) . grad(phi_j)."""
    points, weights = triangle_rule(2 * space.degree - 2)
    _, slopes = basis(space.degree, points)
    # The map from the reference triangle has a constant derivative, which can leave the integral.
    # The integral that remains is the same for every triangle.
    reference = np.einsum("q,iqa,jqb->abij", weights, slopes, slopes)
    inverse = np.linalg.inv(space.mesh.jacobians)
    metric = 2 * space.mesh.areas[:, None, None] * (inverse @ inverse.transpose(0, 2, 1))
    return add_up(space, np.tensordot(metric, reference, axes=2))


def mass(space):
    """The sparse matrix of the integrals of phi_i phi_j."""
    points, weights = triangle_rule(2 * space.degree)
    values, _ = basis(space.degree, points)
    reference = (weights * values) @ values.T
    return add_up(space, 2 * space.mesh.areas[:, None, None] * reference)


def add_up(space, local):
    """Add the matrices (n_triangles, n_basis, n_basis) of all triangles into one sparse matrix."""
    rows = np.broadcast_to(space.triangle_nodes[:, :, None], local.shape)
    columns = np.broadcast_to(space.triangle_nodes[:, None, :], local.shape)
    shape = len(space.nodes), len(space.nodes)
    return sparse.coo_array((local.ravel(), (rows.ravel(), columns.ravel())), shape).tocsr()
