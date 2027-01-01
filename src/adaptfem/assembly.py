"""Assembly of matrices and load vectors, for all triangles at once."""

import numpy as np
from scipy import sparse

from adaptfem.lagrange import basis
from adaptfem.quadrature import interval_rule, triangle_rule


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


def load(space, source):
    """The vector of the integrals of source(x, y) phi_i."""
    # Exact for a source of degree k + 2, so that the quadrature error converges faster than the
    # error of the solution.
    points, weights = triangle_rule(2 * space.degree + 2)
    values, _ = basis(space.degree, points)
    x, y = np.moveaxis(space.mesh.map(points), 2, 0)
    local = 2 * space.mesh.areas[:, None] * (weights * source(x, y)) @ values.T
    return np.bincount(space.triangle_nodes.ravel(), local.ravel(), len(space.nodes))


def boundary_load(space, flux, edges):
    """The vector of the integrals of flux(x, y) phi_i along the given edges."""
    points, weights = interval_rule(2 * space.degree + 2)
    # The edge from (0, 0) to (1, 0) of the reference triangle stands for every edge. Apart from
    # the functions of its two vertices and its midpoint, all others are zero along it.
    values, _ = basis(space.degree, np.column_stack([points, 0 * points]))
    values = values[[0, 1, 5][: space.degree + 1]]
    start, end = np.moveaxis(space.mesh.points[space.mesh.edges[edges]], 1, 0)
    x, y = (start[:, :, None] + (end - start)[:, :, None] * points).transpose(1, 0, 2)
    lengths = np.linalg.norm(end - start, axis=1)
    local = lengths[:, None] * (weights * flux(x, y)) @ values.T
    return np.bincount(space.edge_nodes[edges].ravel(), local.ravel(), len(space.nodes))


def add_up(space, local):
    """Add the matrices (n_triangles, n_basis, n_basis) of all triangles into one sparse matrix."""
    rows = np.broadcast_to(space.triangle_nodes[:, :, None], local.shape)
    columns = np.broadcast_to(space.triangle_nodes[:, None, :], local.shape)
    shape = len(space.nodes), len(space.nodes)
    return sparse.coo_array((local.ravel(), (rows.ravel(), columns.ravel())), shape).tocsr()
