"""Assembly of matrices and load vectors, for all triangles at once."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from adaptfem.lagrange import basis, edge_basis
from adaptfem.quadrature import interval_rule, triangle_rule


def stiffness(space):
    """The sparse matrix of the integrals of grad(phi_i) . grad(phi_j)."""
    inverse = np.linalg.inv(space.mesh.jacobians)
    metric = 2 * space.mesh.areas[:, None, None] * (inverse @ inverse.transpose(0, 2, 1))
    local = np.tensordot(metric, products_of_slopes(space.degree), axes=2)
    return add_up(local, space.triangle_nodes)


def products_of_slopes(degree):
    """The integrals (2, 2, n_basis, n_basis) of d_a phi_i d_b phi_j over the reference triangle.

    The map from there to another triangle has a constant derivative, which can leave the integral.
    The integrals that remain are therefore the same for every triangle.
    """
    points, weights = triangle_rule(2 * degree - 2)
    _, slopes = basis(degree, points)
    return np.einsum("q,iqa,jqb->abij", weights, slopes, slopes)


def mass(space):
    """The sparse matrix of the integrals of phi_i phi_j."""
    points, weights = triangle_rule(2 * space.degree)
    values, _ = basis(space.degree, points)
    reference = (weights * values) @ values.T
    return add_up(2 * space.mesh.areas[:, None, None] * reference, space.triangle_nodes)


def load(space, source):
    """The vector of the integrals of source(x, y) phi_i."""
    # Exact for a source of degree k + 2, so that the quadrature error converges faster than the
    # error of the solution.
    points, weights = triangle_rule(2 * space.degree + 2)
    values, _ = basis(space.degree, points)
    x, y = np.moveaxis(space.mesh.map(points), 2, 0)
    local = 2 * space.mesh.areas[:, None] * (weights * source(x, y)) @ values.T
    return np.bincount(space.triangle_nodes.ravel(), local.ravel(), len(space.nodes))


def pressure_load(space, pressure):
    """The integrals (n_nodes, 2) of pressure d_c phi_i, for nodal values of the pressure."""
    # Exact, because the derivative has one degree less than the pressure.
    points, weights = triangle_rule(2 * space.degree - 1)
    values, slopes = basis(space.degree, points)
    reference = np.einsum("q,jq,iqa->jia", weights, values, slopes)
    local = np.tensordot(pressure[space.triangle_nodes], reference, axes=1)
    local = 2 * space.mesh.areas[:, None, None] * (local @ np.linalg.inv(space.mesh.jacobians))
    nodes, n = space.triangle_nodes.ravel(), len(space.nodes)
    return np.stack([np.bincount(nodes, local[:, :, c].ravel(), n) for c in (0, 1)], axis=1)


def boundary_load(space, flux, edges):
    """The vector of the integrals of flux(x, y) phi_i along the given edges."""
    points, weights = interval_rule(2 * space.degree + 2)
    values = edge_basis(space.degree, points)
    x, y = np.moveaxis(space.mesh.map_edges(points, edges), 2, 0)
    local = space.mesh.edge_lengths[edges][:, None] * (weights * flux(x, y)) @ values.T
    return np.bincount(space.edge_nodes[edges].ravel(), local.ravel(), len(space.nodes))


def add_up(local, unknowns):
    """Add the matrices (n_triangles, n, n) of all triangles into one sparse matrix.

    The array unknowns (n_triangles, n) holds the numbers of their rows and columns.
    """
    rows = np.broadcast_to(unknowns[:, :, None], local.shape)
    columns = np.broadcast_to(unknowns[:, None, :], local.shape)
    return sparse.coo_array((local.ravel(), (rows.ravel(), columns.ravel()))).tocsr()


def solve_system(matrix, right_side, fixed, values):
    """The solution of matrix @ u = right_side whose unknowns number fixed have the given values."""
    free = np.setdiff1d(np.arange(len(right_side)), fixed)
    u = np.zeros(len(right_side))
    u[fixed] = values
    u[free] = spsolve(matrix[free][:, free], (right_side - matrix @ u)[free])
    return u
