"""Assembly of matrices and load vectors, for all triangles at once."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu, spsolve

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


def divergence(space):
    """The sparse matrix (n_nodes, 2 n_nodes) of the integrals of phi_i div(u).

    u is the displacement whose unknowns have the numbers of elasticity.stiffness. The transpose
    takes the nodal values of a pressure to pressure_load.
    """
    points, weights = triangle_rule(2 * space.degree - 1)
    values, slopes = basis(space.degree, points)
    reference = np.einsum("q,iq,jqa->ija", weights, values, slopes)
    inverse = np.linalg.inv(space.mesh.jacobians)
    local = 2 * space.mesh.areas[:, None, None, None] * (reference @ inverse[:, None])
    nodes = space.triangle_nodes
    unknowns = (2 * nodes[:, :, None] + np.arange(2)).reshape(len(nodes), -1)
    return add_up(local.reshape(*nodes.shape, -1), nodes, unknowns)


def boundary_load(space, flux, edges):
    """The vector of the integrals of flux(x, y) phi_i along the given edges."""
    points, weights = interval_rule(2 * space.degree + 2)
    values = edge_basis(space.degree, points)
    x, y = np.moveaxis(space.mesh.map_edges(points, edges), 2, 0)
    local = space.mesh.edge_lengths[edges][:, None] * (weights * flux(x, y)) @ values.T
    return np.bincount(space.edge_nodes[edges].ravel(), local.ravel(), len(space.nodes))


def add_up(local, rows, columns=None):
    """Add the matrices (n_triangles, n, m) of all triangles into one sparse matrix.

    The arrays rows (n_triangles, n) and columns (n_triangles, m) hold the numbers of their rows
    and columns. Without the second one, the numbers are the same.
    """
    columns = rows if columns is None else columns
    rows = np.broadcast_to(rows[:, :, None], local.shape)
    columns = np.broadcast_to(columns[:, None, :], local.shape)
    return sparse.coo_array((local.ravel(), (rows.ravel(), columns.ravel()))).tocsr()


def solve_system(matrix, right_side, fixed, values):
    """The solution of matrix @ u = right_side whose unknowns number fixed have the given values."""
    free = np.setdiff1d(np.arange(len(right_side)), fixed)
    u = np.zeros(len(right_side))
    u[fixed] = values
    u[free] = spsolve(matrix[free][:, free], (right_side - matrix @ u)[free])
    return u


def factorize(matrix, fixed):
    """A function like solve_system for many right sides and values, but always the same matrix.

    After every row is multiplied by a positive number, the symmetric part of the matrix has to be
    positive definite for the free unknowns.
    """
    free = np.setdiff1d(np.arange(matrix.shape[0]), fixed)
    # Such a matrix can be factorized without exchanging rows. This keeps more zeros, and the
    # result does not depend on the units.
    factors = splu(
        matrix[free][:, free].tocsc(),
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0,
        options={"SymmetricMode": True},
    )

    def solve(right_side, values):
        u = np.zeros(len(right_side))
        u[fixed] = values
        u[free] = factors.solve((right_side - matrix @ u)[free])
        return u

    return solve
