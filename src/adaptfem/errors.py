"""Errors against an exact solution, integrated over every triangle.

If the gradient of the exact solution is unbounded at a vertex of the mesh, this vertex has to be
given as singular_point. Otherwise the error near it is underestimated.

With a temperature, the material and the stress are those of thermoelasticity.
"""

import numpy as np

from adaptfem import elasticity, thermoelasticity
from adaptfem.lagrange import basis
from adaptfem.quadrature import corner_rule, triangle_rule

# Where the components xx, yy and xy stand in a matrix.
COMPONENTS = (0, 0), (1, 1), (0, 1)


def l2_error(space, u, exact, singular_point=None):
    """The L2 norm of u - exact(x, y)."""
    total = 0.0
    for triangles, points, weights in error_rules(space, singular_point):
        values, _ = basis(space.degree, points)
        x, y = np.moveaxis(space.mesh.map(points, triangles), 2, 0)
        squares = (u[space.triangle_nodes[triangles]] @ values - exact(x, y)) ** 2
        total += np.sum(2 * space.mesh.areas[triangles] * (squares @ weights))
    return np.sqrt(total)


def h1_seminorm_error(space, u, exact_gradient, singular_point=None):
    """The L2 norm of grad(u) - exact_gradient(x, y), which returns the two components."""
    total = 0.0
    for triangles, points, weights in error_rules(space, singular_point):
        u_x, u_y = np.moveaxis(space.gradient(u, points, triangles), 2, 0)
        exact_x, exact_y = exact_gradient(*np.moveaxis(space.mesh.map(points, triangles), 2, 0))
        squares = (u_x - exact_x) ** 2 + (u_y - exact_y) ** 2
        total += np.sum(2 * space.mesh.areas[triangles] * (squares @ weights))
    return np.sqrt(total)


def energy_error(space, u, material, exact_stress, singular_point=None, temperature=None):
    """The energy norm of the error of a displacement.

    Its square is the integral of stress : strain for the error. exact_stress(x, y) returns the
    components xx, yy and xy. With a temperature, the stress is the thermal stress, and the strain
    is the one that its error would cause at a constant temperature.
    """
    lam, mu = material[:2]

    def energy(xx, yy, xy):
        # The strain of a stress s is (s - lambda / (2 lambda + 2 mu) trace(s) I) / (2 mu).
        part_of_trace = lam / (2 * lam + 2 * mu) * (xx + yy) ** 2
        return (xx**2 + yy**2 + 2 * xy**2 - part_of_trace) / (2 * mu)

    return norm_of_stress_error(
        energy, space, u, material, exact_stress, singular_point, temperature
    )


def stress_error(space, u, material, exact_stress, singular_point=None, temperature=None):
    """The L2 norm of the error of the stress. exact_stress is the same as in energy_error."""

    def squares(xx, yy, xy):
        return xx**2 + yy**2 + 2 * xy**2

    return norm_of_stress_error(
        squares, space, u, material, exact_stress, singular_point, temperature
    )


def norm_of_stress_error(squares, space, u, material, exact_stress, singular_point, temperature):
    total = 0.0
    for triangles, points, weights in error_rules(space, singular_point):
        if temperature is None:
            computed = elasticity.stress(space, u, material, points, triangles)
        else:
            computed = thermoelasticity.stress(space, u, material, temperature, points, triangles)
        exact = exact_stress(*np.moveaxis(space.mesh.map(points, triangles), 2, 0))
        errors = (computed[:, :, *at] - s for at, s in zip(COMPONENTS, exact, strict=True))
        total += np.sum(2 * space.mesh.areas[triangles] * (squares(*errors) @ weights))
    return np.sqrt(total)


def error_rules(space, singular_point):
    """Groups of triangles, each with the points and weights that fit them."""
    # For a smooth solution the squared error is a polynomial of degree 2k + 2 up to terms of
    # higher order in h. Two more degrees also integrate the first of those terms.
    points, weights = triangle_rule(2 * space.degree + 4)
    if singular_point is None:
        return [(slice(None), points, weights)]

    singular = np.all(space.mesh.points[space.mesh.triangles] == singular_point, axis=2)
    if not singular.any():
        raise ValueError("the singular point has to be a vertex of the mesh")
    groups = [(~singular.any(axis=1), points, weights)]
    points, weights = corner_rule()
    barycentric = np.column_stack([1 - points.sum(axis=1), points])
    for vertex in range(3):
        # The first barycentric coordinate belongs to the singular point.
        groups.append((singular[:, vertex], np.roll(barycentric, vertex, axis=1)[:, 1:], weights))
    return groups
