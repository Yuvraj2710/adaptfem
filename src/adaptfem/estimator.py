"""Residual a posteriori error estimators for the Poisson equation, elasticity and thermal stress.

Source: R. Verfürth, Adaptive Finite Element Methods, lecture notes, Ruhr-Universität Bochum,
winter term 2018/19, section II.1.9 for degree 1, II.3.1.3 for higher degrees and II.3.3.3 for
elasticity. The notes replace the source and the flux by their mean values on each triangle and
edge, and add the difference to the bound. Here both are integrated as given.

The boundary values are zero in the notes. Source of the term for other values: M. Feischl, M. Page
and D. Praetorius, Convergence and Quasi-Optimality of Adaptive FEM with Inhomogeneous Dirichlet
Data, arXiv:1306.5100, equation (31) and proposition 2, for degree 1.

The estimator for the thermal stress has no source. It is derived from the other two in
docs/thermoelasticity.md.
"""

import numpy as np

from adaptfem import elasticity, thermoelasticity
from adaptfem.elasticity import component
from adaptfem.lagrange import basis, edge_basis
from adaptfem.mesh import EDGE_VERTICES
from adaptfem.quadrature import interval_rule, triangle_rule

# The vertices of the reference triangle. The values there describe any linear function on it.
VERTICES = np.array([(0, 0), (1, 0), (0, 1)])


def estimate(space, u, source, boundary_value, flux=None, flux_edges=()):
    """The squared error indicator of every triangle. The arguments are those of poisson.solve.

    The square root of their sum bounds the H1 seminorm of the error up to an unknown constant that
    depends on the angles of the triangles.
    """
    fixed_edges = space.mesh.boundary_edges_except(flux_edges)
    residuals = residual_terms(space, space.gradient(u, VERTICES), source, flux, flux_edges)
    return residuals + boundary_value_terms(space, u, boundary_value, fixed_edges)


def estimate_elastic(
    space, u, material, force, displacement, traction=None, traction_edges=((), ())
):
    """The same for the energy norm of the error in elasticity.

    The arguments are those of elasticity.solve. The unknown constant depends on the angles of the
    triangles and on the domain, but not on the material.
    """
    stresses = elasticity.stress(space, u, material, VERTICES)
    return stress_terms(space, stresses, u, material, force, displacement, traction, traction_edges)


def estimate_thermoelastic(
    space,
    u,
    material,
    temperature,
    force,
    displacement,
    traction=None,
    traction_edges=((), ()),
    *,
    temperature_indicators,
):
    """The same for the energy norm of the error of the thermal stress.

    temperature_indicators is what estimate returns for the temperature, and the other arguments are
    those of thermoelasticity.solve. The estimate also bounds the error of the gradient of the
    temperature, so it can be far larger than the error of the stress alone.
    """
    lam, mu, beta = material
    areas = space.mesh.areas
    stresses = thermoelasticity.stress(space, u, material, temperature, VERTICES)
    indicators = stress_terms(
        space, stresses, u, (lam, mu), force, displacement, traction, traction_edges
    )
    points, weights = triangle_rule(2 * space.degree)
    values, _ = basis(space.degree, points)
    left_out = values - thermoelasticity.lowered_basis(space.degree, points)
    squares = 2 * areas * ((temperature[space.triangle_nodes] @ left_out) ** 2 @ weights)
    # The error of the temperature is needed in the L2 norm. Up to a constant, this is at most the
    # H1 seminorm times the size of the domain, and the area stands for the square of that size.
    squares += areas.sum() * temperature_indicators
    # The energy of a stress beta T in both directions is beta^2 T^2 / (lam + mu).
    return indicators + beta**2 / (lam + mu) * squares


def stress_terms(space, stresses, u, material, force, displacement, traction, traction_edges):
    """The indicators of a stress with the values (n_triangles, 3, 2, 2) at the vertices."""
    lam, mu = material
    indicators = np.zeros(len(space.mesh.triangles))
    for c in (0, 1):
        # Each row of the stress has its own equation and its own conditions on the boundary.
        row, edges = stresses[:, :, c], traction_edges[c]
        residuals = residual_terms(space, row, component(force, c), component(traction, c), edges)
        fixed_edges = space.mesh.boundary_edges_except(edges)
        gaps = boundary_value_terms(space, u[:, c], component(displacement, c), fixed_edges)
        # The energy of a strain e is at least 2 mu e : e, which turns the bound by the residuals
        # into one for the energy norm. It is at most 2 (lam + mu) e : e, and this is used for the
        # error that starts from the boundary values.
        indicators += residuals / (2 * mu) + 2 * (lam + mu) * gaps
    return indicators


def residual_terms(space, field, source, flux=None, flux_edges=()):
    """How far a vector field, such as the gradient of u, is from -div(field) = source.

    The field is linear on every triangle, and field (n_triangles, 3, 2) holds its values at the
    three vertices. Every triangle gets

    - h^2 times the squared L2 norm of source + div(field), with the longest edge h,
    - for every interior edge, half of its length times the squared L2 norm of the jump of the
      normal component, so that each of the two triangles gets one half,
    - for every edge with a flux, its length times the squared L2 norm of flux minus the normal
      component.
    """
    mesh, flux_edges = space.mesh, np.asarray(flux_edges, dtype=int)
    ends = mesh.triangles[:, EDGE_VERTICES]
    sides = np.diff(mesh.points[ends], axis=2)[:, :, 0]
    normals = np.stack([sides[:, :, 1], -sides[:, :, 0]], axis=2)
    # The normals point outward and are as long as the edge. This gives the normal component times
    # the length at both ends of every edge.
    outflow = np.einsum("tied,tid->tie", field[:, EDGE_VERTICES], normals)

    points, weights = triangle_rule(2 * space.degree + 2)
    x, y = np.moveaxis(mesh.map(points), 2, 0)
    # By the divergence theorem, which needs only the mean along each edge.
    divergence = outflow.mean(axis=2).sum(axis=1) / mesh.areas
    squares = np.sum(weights * (source(x, y) + divergence[:, None]) ** 2, axis=1)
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


def boundary_value_terms(space, u, boundary_value, edges):
    """How far u is from its boundary values on the given edges.

    The triangle at each of them gets the length of the edge times the squared L2 norm of the
    derivative of boundary_value - u along the edge.
    """
    # Exact for boundary values of degree k + 2, like the integrals of the source in the solver.
    points, weights = interval_rule(2 * space.degree + 4)
    x, y = np.moveaxis(space.mesh.map_edges(points, edges), 2, 0)
    nodal_values = u[space.edge_nodes[edges]]
    gaps = boundary_value(x, y) - nodal_values @ edge_basis(space.degree, points)
    # There is no formula for the derivative of boundary_value. The matrix takes the gaps at the
    # points to the derivative there of the polynomial through them.
    powers = np.arange(len(points))
    slopes = powers * points[:, None] ** np.maximum(powers - 1, 0)
    derivative = slopes @ np.linalg.inv(points[:, None] ** powers)
    # It refers to points between 0 and 1, and this cancels the length of the edge.
    along = np.zeros(len(space.mesh.edges))
    along[edges] = (gaps @ derivative.T) ** 2 @ weights
    return along[space.mesh.triangle_edges].sum(axis=1)
