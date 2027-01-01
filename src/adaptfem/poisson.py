"""The Poisson equation with Dirichlet and Neumann conditions."""

import numpy as np
from scipy.sparse.linalg import spsolve

from adaptfem.assembly import boundary_load, load, stiffness


def solve(space, source, boundary_value, flux=None, flux_edges=()):
    """Nodal values of the solution of -div(grad(u)) = source.

    The outward normal derivative of u equals flux(x, y) on the boundary edges listed in
    flux_edges, and u equals boundary_value(x, y) on all other boundary edges.
    """
    mesh = space.mesh
    flux_edges = np.unique(np.asarray(flux_edges, dtype=int))
    if not np.all(np.isin(flux_edges, mesh.boundary_edges)):
        raise ValueError("flux_edges contains an edge that is not on the boundary")
    fixed_edges = np.setdiff1d(mesh.boundary_edges, flux_edges)
    if len(fixed_edges) == 0:
        raise ValueError("without a boundary value the solution is only unique up to a constant")

    matrix, right_side = stiffness(space), load(space, source)
    if len(flux_edges) > 0:
        right_side += boundary_load(space, flux, flux_edges)

    fixed = np.unique(space.edge_nodes[fixed_edges])
    free = np.setdiff1d(np.arange(len(space.nodes)), fixed)
    u = np.zeros(len(space.nodes))
    u[fixed] = boundary_value(*space.nodes[fixed].T)
    # The default ordering ignores that the matrix is symmetric and took about three times as long
    # on large P2 meshes.
    u[free] = spsolve(
        matrix[free][:, free], (right_side - matrix @ u)[free], permc_spec="MMD_AT_PLUS_A"
    )
    return u
