"""Linear elasticity of an isotropic material in plane strain or plane stress.

A displacement is an array (n_nodes, 2) with a column for each direction. The material is the pair
of Lamé parameters lambda and mu.
"""

import numpy as np

from adaptfem.assembly import add_up, boundary_load, load, products_of_slopes, solve_system


def plane_strain(young, poisson):
    """The material of a body that cannot stretch normal to the plane."""
    return young * poisson / ((1 + poisson) * (1 - 2 * poisson)), young / (2 * (1 + poisson))


def plane_stress(young, poisson):
    """The material of a thin plate, which is free of stress normal to the plane.

    This condition determines the strain normal to the plane. Eliminating it changes only the first
    parameter, from lambda to 2 lambda mu / (lambda + 2 mu).
    """
    return young * poisson / (1 - poisson**2), young / (2 * (1 + poisson))


def stress(space, u, material, points, triangles=slice(None)):
    """Stresses (n_triangles, n_points, 2, 2) at reference points in all or some triangles."""
    lam, mu = material
    slopes = np.stack([space.gradient(u[:, c], points, triangles) for c in (0, 1)], axis=2)
    dilation = np.trace(slopes, axis1=2, axis2=3)[:, :, None, None]
    return lam * dilation * np.eye(2) + mu * (slopes + slopes.swapaxes(2, 3))


def stiffness(space, material):
    """The sparse matrix of the integrals of stress(phi_i) : grad(phi_j).

    Unknown number 2 n + c is the component c of the displacement at node n.
    """
    lam, mu = material
    inverse = np.linalg.inv(space.mesh.jacobians)
    metric = np.einsum("t,tac,tbd->tcdab", 2 * space.mesh.areas, inverse, inverse)
    # The integrals of d_c phi_i d_d phi_j, with the indices triangle, c, d, i, j. In the product of
    # two vector-valued functions, c and d are the directions in which phi_i and phi_j point.
    products = np.tensordot(metric, products_of_slopes(space.degree), axes=2)
    local = lam * products + mu * products.swapaxes(1, 2)
    local[:, [0, 1], [0, 1]] += mu * (products[:, 0, 0] + products[:, 1, 1])[:, None]
    unknowns = 2 * space.triangle_nodes[:, :, None] + np.arange(2)
    n = 2 * space.triangle_nodes.shape[1]
    return add_up(local.transpose(0, 3, 1, 4, 2).reshape(-1, n, n), unknowns.reshape(-1, n))


def solve(
    space, material, force, displacement, traction=None, traction_edges=((), ()), extra_load=0.0
):
    """Nodal displacements of the solution of -div(stress(u)) = force.

    Each direction has its own conditions on the boundary. On the edges listed in traction_edges[c],
    the component c of the traction, which is the stress times the outward normal, equals that of
    traction(x, y). On all other boundary edges, the component c of u equals that of
    displacement(x, y). The functions force, displacement and traction return two components.
    An extra_load (n_nodes, 2) is added to the load vector of force and traction.
    """
    right_side, fixed, values = conditions(
        space, force, displacement, traction, traction_edges, extra_load
    )
    return solve_system(stiffness(space, material), right_side, fixed, values).reshape(-1, 2)


def conditions(space, force, displacement, traction=None, traction_edges=((), ()), extra_load=0.0):
    """The load vector, the numbers of the given unknowns, and their values."""
    fixed, values, right_side = [], [], np.zeros((len(space.nodes), 2)) + extra_load
    for c in (0, 1):
        edges = np.unique(np.asarray(traction_edges[c], dtype=int))
        right_side[:, c] += load(space, component(force, c))
        if len(edges) > 0:
            right_side[:, c] += boundary_load(space, component(traction, c), edges)
        nodes = np.unique(space.edge_nodes[space.mesh.boundary_edges_except(edges)])
        fixed.append(2 * nodes + c)
        values.append(np.broadcast_to(displacement(*space.nodes[nodes].T)[c], len(nodes)))

    fixed = np.concatenate(fixed)
    # Without any given displacement there is no matrix, which NumPy before 2.4.5 does not accept.
    if len(fixed) < 3 or np.linalg.matrix_rank(rigid_motions(space)[fixed]) < 3:
        raise ValueError("the body can still move, because too few displacements are given")
    return right_side.ravel(), fixed, np.concatenate(values)


def component(function, c):
    return lambda x, y: function(x, y)[c]


def rigid_motions(space):
    """A matrix whose columns are two translations and a rotation around the center."""
    x, y = (space.nodes - space.nodes.mean(axis=0)).T
    motions = np.zeros((len(x), 2, 3))
    motions[:, 0, 0] = motions[:, 1, 1] = 1
    motions[:, 0, 2], motions[:, 1, 2] = -y, x
    return motions.reshape(-1, 3)
