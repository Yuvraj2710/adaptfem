"""Residual a posteriori error estimators, for steady problems and for the coupled one over time.

Source: R. Verfürth, Adaptive Finite Element Methods, lecture notes, Ruhr-Universität Bochum,
winter term 2018/19, section II.1.9 for degree 1, II.3.1.3 for higher degrees and II.3.3.3 for
elasticity. The notes replace the source and the flux by their mean values on each triangle and
edge, and add the difference to the bound. Here both are integrated as given.

The boundary values are zero in the notes. Source of the term for other values: M. Feischl, M. Page
and D. Praetorius, Convergence and Quasi-Optimality of Adaptive FEM with Inhomogeneous Dirichlet
Data, arXiv:1306.5100, equation (31) and proposition 2, for degree 1.

The estimator for the thermal stress has no source. It is derived from the other two in
docs/thermoelasticity.md. The one for the problem over time follows A. Ern and S. Meunier, A
posteriori error analysis of Euler-Galerkin approximations to coupled elliptic-parabolic problems,
ESAIM: M2AN 43 (2009) 353-375, theorem 4.1. The error of the steps is measured by an auxiliary
problem instead, as in section II.4.8 of the notes. The derivation is in docs/transient.md.
"""

from itertools import pairwise

import numpy as np

from adaptfem import elasticity, poisson, thermoelasticity
from adaptfem.assembly import factorize, mass, stiffness
from adaptfem.elasticity import component
from adaptfem.lagrange import basis, edge_basis
from adaptfem.mesh import EDGE_VERTICES
from adaptfem.quadrature import interval_rule, triangle_rule
from adaptfem.transient import at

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


def estimate_transient(space, u, temperature, material, heat, times, loading, heating, before=None):
    """Squared error indicators of a solution over time, for every triangle and for every step.

    u and temperature are what transient.solve returns for the other arguments, with at least one
    step. The square root of the sum of all indicators bounds the error over the whole time, in the
    norm of docs/transient.md and up to an unknown constant. This depends on the angles of the
    triangles and on the domain. The indicators of the triangles belong to the mesh, and those of
    the steps to their lengths.

    The estimate knows the loads, the heat sources and the given values only at the times. It takes
    them as linear in between, and the state before as exact.
    """
    (_, _, beta), (capacity, conductivity, reference) = material, heat
    in_time, start = step_terms(space, temperature, material, heat, times, heating)
    in_space = stress_over_time(space, u, temperature, material, times, loading)

    points, weights = inner_rule(space)
    values, _ = basis(space.degree, points)

    def content(u, temperature):
        """The heat content at the inner points."""
        dilation = sum(space.gradient(u[:, c], points)[:, :, c] for c in (0, 1))
        return capacity * temperature[space.triangle_nodes] @ values + reference * beta * dilation

    def conduction_terms(temperature, rate, source, wall, flux=None, flux_edges=()):
        """The indicators of the heat equation for a given rate of the heat content."""
        field = conductivity * space.gradient(temperature, VERTICES)
        rest = residual_terms(space, field, lambda x, y: source(x, y) - rate, flux, flux_edges)
        indicators = rest / (conductivity * reference)
        edges = space.mesh.boundary_edges_except(flux_edges)
        if len(edges) > 0:
            gaps = boundary_value_terms(space, temperature, wall, edges)
            indicators += conductivity / reference * gaps
        return indicators

    # No heat flows in the first instant, but the heat content only stays the same on average.
    old = (0, 0) if before is None else before
    gained = content(u[0] - old[0], temperature[0] - old[1])
    in_space += 2 * space.mesh.areas * (gained**2 @ weights) / (capacity * reference)

    # The residual changes linearly in a step, so the mean of its squares at both ends is an upper
    # bound for the mean over the step.
    for n, step in enumerate(np.diff(times)):
        rate = content(u[n + 1] - u[n], temperature[n + 1] - temperature[n]) / step
        ends = (temperature[n] if n > 0 else start, times[n]), (temperature[n + 1], times[n + 1])
        for state, time in ends:
            in_space += step / 2 * conduction_terms(state, rate, *at(time, heating))
    return in_space, in_time


def step_terms(space, temperature, material, heat, times, heating):
    """The indicators of the steps, and the temperature at the start with that of the walls.

    The heat equation holds at the end of every step for all functions of the space. At the start
    it does not, and how far it is from that is measured by the solution of a linear system.
    """
    (lam, mu, beta), (capacity, conductivity, reference) = material, heat
    steps = np.diff(times)
    data = [poisson.conditions(space, *at(time, heating)) for time in times]
    (_, walls, given), loads = data[0], [load for load, _, _ in data]
    storage, conduction = capacity * mass(space), conductivity * stiffness(space)
    solve = factorize(storage / (times[-1] - times[0]) + conduction, walls)

    def indicator(n, start):
        change = loads[n] - loads[n + 1] + conduction @ (temperature[n + 1] - start)
        return steps[n] / 3 * (change @ solve(change, 0 * walls)) / reference

    # The temperature of a wall can jump at the start, and a state before can be rough. The first
    # step then starts from a changed temperature, and the change is added to the estimate. It is
    # either zero away from the walls or the whole change in this step, whichever costs less.
    def first_indicator(lift):
        square = 1 + reference * beta**2 / (capacity * (lam + mu))
        square *= lift @ (storage @ lift)
        square += steps[0] / 3 * (lift @ (conduction @ lift))
        return square / reference + indicator(0, temperature[0] + lift)

    lifts = np.zeros(len(space.nodes)), temperature[1] - temperature[0]
    for lift in lifts:
        lift[walls] = given - temperature[0][walls]
    lift = min(lifts, key=first_indicator)
    others = [indicator(n, temperature[n]) for n in range(1, len(steps))]
    return np.array([first_indicator(lift), *others]), temperature[0] + lift


def stress_over_time(space, u, temperature, material, times, loading):
    """The indicators of the balance of forces at the first time and of all its changes.

    The errors of the changes can add up. So the square of the sum of their sizes counts, and not
    the sum of the squares. Every triangle gets its share of it.
    """

    def change(function, time, earlier):
        def value(x, y):
            pairs = zip(function(x, y, time), function(x, y, earlier), strict=True)
            return [new - old for new, old in pairs]

        return value

    data = [at(times[0], loading)]
    for earlier, time in pairwise(times):
        data.append([change(f, time, earlier) if callable(f) else f for f in loading])
    fields = (np.diff(field, axis=0, prepend=0 * field[:1]) for field in (u, temperature))
    changes = [
        coupled_stress_terms(space, *states, material, *loads)
        for *states, loads in zip(*fields, data, strict=True)
    ]
    sizes = np.sqrt(np.sum(changes, axis=1))
    return sizes.sum() * sum(
        squares / size for squares, size in zip(changes, sizes, strict=True) if size > 0
    )


def coupled_stress_terms(
    space, u, temperature, material, force, displacement, traction=None, traction_edges=((), ())
):
    """stress_terms for the stress of transient.solve, which contains the whole temperature.

    The pressure beta T is continuous and leaves no jumps. It acts like the force -beta grad(T) and,
    on the edges with a given traction, like a further traction beta T along the normal.
    """
    lam, mu, beta = material
    stresses = elasticity.stress(space, u, (lam, mu), VERTICES)
    slopes = beta * space.gradient(temperature, inner_rule(space)[0])
    normals = np.zeros((len(space.mesh.edges), 2))
    normals[space.mesh.triangle_edges] = outward_normals(space.mesh)
    normals /= space.mesh.edge_lengths[:, None]
    values = edge_basis(space.degree, edge_rule(space)[0])

    def row(c):
        edges = np.asarray(traction_edges[c], dtype=int)
        pressure = beta * temperature[space.edge_nodes[edges]] @ values
        return row_terms(
            space,
            stresses[:, :, c],
            u[:, c],
            (lam, mu),
            lambda x, y: force(x, y)[c] - slopes[:, :, c],
            component(displacement, c),
            lambda x, y: traction(x, y)[c] + normals[edges, c, None] * pressure,
            edges,
        )

    return row(0) + row(1)


def stress_terms(space, stresses, u, material, force, displacement, traction, traction_edges):
    """The indicators of a stress with the values (n_triangles, 3, 2, 2) at the vertices."""

    def row(c):
        data = [component(function, c) for function in (force, displacement, traction)]
        return row_terms(space, stresses[:, :, c], u[:, c], material, *data, traction_edges[c])

    return row(0) + row(1)


def row_terms(space, row, u, material, force, displacement, traction, edges):
    """The part of one row of the stress, with its own equation and conditions on the boundary."""
    lam, mu = material
    residuals = residual_terms(space, row, force, traction, edges)
    gaps = boundary_value_terms(space, u, displacement, space.mesh.boundary_edges_except(edges))
    # The energy of a strain e is at least 2 mu e : e, which turns the bound by the residuals into
    # one for the energy norm. It is at most 2 (lam + mu) e : e, and this is used for the error
    # that starts from the boundary values.
    return residuals / (2 * mu) + 2 * (lam + mu) * gaps


def inner_rule(space):
    """The points and weights in the triangles at which residual_terms takes the source."""
    return triangle_rule(2 * space.degree + 2)


def edge_rule(space):
    """The same along the edges for the flux."""
    return interval_rule(2 * space.degree + 2)


def outward_normals(mesh):
    """Normals (n_triangles, 3, 2) of the local edges that are as long as the edge."""
    sides = np.diff(mesh.points[mesh.triangles[:, EDGE_VERTICES]], axis=2)[:, :, 0]
    return np.stack([sides[:, :, 1], -sides[:, :, 0]], axis=2)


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
    # The normal component times the length of the edge, at both ends of every edge.
    outflow = np.einsum("tied,tid->tie", field[:, EDGE_VERTICES], outward_normals(mesh))

    points, weights = inner_rule(space)
    x, y = np.moveaxis(mesh.map(points), 2, 0)
    # By the divergence theorem, which needs only the mean along each edge.
    divergence = outflow.mean(axis=2).sum(axis=1) / mesh.areas
    squares = np.sum(weights * (source(x, y) + divergence[:, None]) ** 2, axis=1)
    diameters = mesh.edge_lengths[mesh.triangle_edges].max(axis=1)
    inside = diameters**2 * 2 * mesh.areas * squares

    # The normals of two neighbours are opposite, so the sum of their outflows is the jump. Both
    # have to be added at the same end, and mesh.edges lists the end with the smaller number first.
    ends = mesh.triangles[:, EDGE_VERTICES]
    second = ends > ends[:, :, ::-1]
    numbers = 2 * mesh.triangle_edges[:, :, None] + second
    jumps = np.bincount(numbers.ravel(), outflow.ravel(), 2 * len(mesh.edges)).reshape(-1, 2)
    points, weights = edge_rule(space)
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
