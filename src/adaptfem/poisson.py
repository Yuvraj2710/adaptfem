"""The Poisson equation with Dirichlet and Neumann conditions."""

import numpy as np

from adaptfem.assembly import boundary_load, load, solve_system, stiffness


def solve(space, source, boundary_value, flux=None, flux_edges=()):
    """Nodal values of the solution of -div(grad(u)) = source.

    The outward normal derivative of u equals flux(x, y) on the boundary edges listed in
    flux_edges, and u equals boundary_value(x, y) on all other boundary edges.
    """
    right_side, fixed, values = conditions(space, source, boundary_value, flux, flux_edges)
    if len(fixed) == 0:
        raise ValueError("without a boundary value the solution is only unique up to a constant")
    return solve_system(stiffness(space), right_side, fixed, values)


def conditions(space, source, boundary_value, flux=None, flux_edges=()):
    """The load vector, the numbers of the nodes with a given value, and these values.

    boundary_value can be None if flux_edges contains all boundary edges.
    """
    flux_edges = np.unique(np.asarray(flux_edges, dtype=int))
    right_side = load(space, source)
    if len(flux_edges) > 0:
        right_side += boundary_load(space, flux, flux_edges)
    fixed = np.unique(space.edge_nodes[space.mesh.boundary_edges_except(flux_edges)])
    values = boundary_value(*space.nodes[fixed].T) if len(fixed) > 0 else 0
    return right_side, fixed, np.broadcast_to(values, len(fixed))
