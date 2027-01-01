"""Thermal stress in plane strain or plane stress, with a one-way coupling to the temperature.

A heated body tends to expand by the same strain in every direction, and only the rest of its strain
causes stress. This subtracts beta T from both normal stresses of linear elasticity. The temperature
T is measured from the one at which the body is free of stress, and beta is the pressure per degree
in a body that cannot expand. The material is the triple of the Lamé parameters lambda and mu and of
beta.

The temperature is an array of nodal values in the same space as the displacement, and does not
depend on it. In a steady state it is the solution of poisson.solve, with the heat source and the
flux divided by the conductivity. Only a part of it enters the stress, as the function stress
explains.
"""

import numpy as np

from adaptfem import elasticity
from adaptfem.assembly import pressure_load
from adaptfem.lagrange import basis
from adaptfem.quadrature import triangle_rule


def plane_strain(young, poisson, expansion):
    """The material of a body that cannot stretch normal to the plane, even when it is heated.

    This takes the stress poisson * (stress_xx + stress_yy) - young * expansion * T in that
    direction, which the functions below do not return.
    """
    return (*elasticity.plane_strain(young, poisson), young * expansion / (1 - 2 * poisson))


def plane_stress(young, poisson, expansion):
    """The material of a thin plate, which is free of stress normal to the plane."""
    return (*elasticity.plane_stress(young, poisson), young * expansion / (1 - poisson))


def lowered_basis(degree, points):
    """Values (n_basis, n_points) of the best approximations of the basis with one degree less.

    The best approximation of a function has the same integral as the function itself with every
    polynomial of that degree.
    """

    def lower(points):
        return np.ones((1, len(points))) if degree == 1 else basis(degree - 1, points)[0]

    places, weights = triangle_rule(2 * degree - 1)
    values, _ = basis(degree, places)
    weighted = lower(places) * weights
    return np.linalg.solve(weighted @ lower(places).T, weighted @ values.T).T @ lower(points)


def stress(space, u, material, temperature, points, triangles=slice(None)):
    """Stresses (n_triangles, n_points, 2, 2) at reference points in all or some triangles.

    In every triangle the strain has one degree less than the temperature, so the displacement can
    only respond to the part of the temperature that has this lower degree. Only this part enters
    the stress. The rest would cause a false stress, which is larger than the true one if the
    material is nearly incompressible.
    """
    lam, mu, beta = material
    values = lowered_basis(space.degree, points)
    pressure = beta * temperature[space.triangle_nodes[triangles]] @ values
    elastic = elasticity.stress(space, u, (lam, mu), points, triangles)
    return elastic - pressure[:, :, None, None] * np.eye(2)


def solve(
    space, material, temperature, force, displacement, traction=None, traction_edges=((), ())
):
    """Nodal displacements of the solution of -div(stress) = force at the given temperature.

    The other arguments are those of elasticity.solve. The traction belongs to the whole stress, so
    it is zero on a free side at any temperature.
    """
    lam, mu, beta = material
    thermal_load = pressure_load(space, beta * temperature)
    return elasticity.solve(
        space, (lam, mu), force, displacement, traction, traction_edges, thermal_load
    )
