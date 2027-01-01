"""The residual a posteriori error estimator for the Poisson equation.

Source: R. Verfürth, Adaptive Finite Element Methods, lecture notes, Ruhr-Universität Bochum,
winter term 2018/19, section II.1.9 for degree 1 and II.3.1.3 for higher degrees. The notes replace
the source and the flux by their mean values on each triangle and edge, and add the difference to
the bound. Here both are integrated as given.
"""

import numpy as np

from adaptfem.mesh import EDGE_VERTICES
from adaptfem.quadrature import interval_rule, triangle_rule


def estimate(space, u, source, flux=None, flux_edges=()):
    """The squared error indicator of every triangle. The arguments are those of poisson.solve.

    The square root of their sum bounds the H1 seminorm of the error up to an unknown constant that
    depends on the angles of the triangles. An indicator consists of

    - h^2 times the squared L2 norm of source + div(grad(u)), with the longest edge h,
    - for every interior edge, half of its length times the squared L2 norm of the jump of the
      normal derivative of u, so that each of the two triangles gets one half,
    - for every edge with a flux, its length times the squared L2 norm of flux minus the normal
      derivative of u.
    """
    mesh, flux_edges = space.mesh, np.asarray(flux_edges, dtype=int)
    # The gradient is linear on every triangle, so its values at the three vertices describe it.
    gradients = space.gradient(u, np.array([(0, 0), (1, 0), (0, 1)]))
    ends = mesh.triangles[:, EDGE_VERTICES]
    sides = np.diff(mesh.points[ends], axis=2)[:, :, 0]
    normals = np.stack([sides[:, :, 1], -sides[:, :, 0]], axis=2)
    # The normals point outward and are as long as the edge. This gives the normal derivative
    # times the length at both ends of every edge.
    outflow = np.einsum("tied,tid->tie", gradients[:, EDGE_VERTICES], normals)

    points, weights = triangle_rule(2 * space.degree + 2)
    x, y = np.moveaxis(mesh.map(points), 2, 0)
    # By the divergence theorem, which needs only the mean along each edge.
    laplacian = outflow.mean(axis=2).sum(axis=1) / mesh.areas
    squares = np.sum(weights * (source(x, y) + laplacian[:, None]) ** 2, axis=1)
    diameters = mesh.edge_lengths[mesh.triangle_edges].max(axis=1)
    inside = diameters**2 * 2 * mesh.areas * squares

    # The normals of two neighbours are opposite, so the sum of their outflows is the jump. Both
    # have to be added at the same end, and mesh.edges lists the end with the smaller number first.
    second = ends > ends[:, :, ::-1]
    numbers = 2 * mesh.triangle_edges[:, :, None] + second
    jumps = np.bincount(numbers.ravel(), outflow.ravel(), 2 * len(mesh.edges)).reshape(-1, 2)
    points, weights = interval_rule(2 * space.degree + 2)
    residuals = jumps @ np.stack([1 - points, points])
    share = np.full(len(mesh.edges), 0.5)
    share[mesh.boundary_edges] = 0
    if len(flux_edges) > 0:
        x, y = np.moveaxis(mesh.map_edges(points, flux_edges), 2, 0)
        residuals[flux_edges] -= mesh.edge_lengths[flux_edges, None] * flux(x, y)
        share[flux_edges] = 1
    # The residuals contain the length of the edge, so this is the length times the squared norm.
    along = share * (residuals**2 @ weights)
    return inside + along[mesh.triangle_edges].sum(axis=1)
