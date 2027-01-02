"""Temperature and deformation that change over time and act on each other.

A body gets warmer if it is compressed suddenly. The heat then spreads, and the temperature causes
thermal stress. In Biot's linear theory, the displacement u and the temperature T satisfy

    -div(stress) = force
    d/dt (capacity * T + reference * beta * div(u)) - div(conductivity * grad(T)) = source

with the stress and the material of thermoelasticity. T is measured from the temperature at which
the body is free of stress, and reference is this temperature above absolute zero. The heat is the
triple of the capacity, which is the heat per volume and degree at constant strain, of the
conductivity and of the reference. Inertia is neglected.

Sources: W. Pabst, The linear theory of thermoelasticity from the viewpoint of rational
thermomechanics, Ceramics - Silikáty 49 (2005) 242-251, equations (81) and (86), and S. Alfat,
M. Kimura and Alifian M. M., Phase field models for thermal fracturing and their variational
structures, arXiv:2110.08043, equation (2.1b).
"""

import numpy as np
from scipy import sparse

from adaptfem import elasticity, poisson, thermoelasticity
from adaptfem.assembly import divergence, factorize, mass, stiffness


def plane_strain(young, poisson, expansion, capacity, conductivity, reference):
    """The material and the heat of a body that cannot stretch normal to the plane."""
    material = thermoelasticity.plane_strain(young, poisson, expansion)
    return material, (capacity, conductivity, reference)


def plane_stress(young, poisson, expansion, capacity, conductivity, reference):
    """The same for a thin plate that loses no heat through its faces.

    The plate also gets thicker or thinner, and this takes up heat. Its strain normal to the plane
    is eliminated as in the stress, which adds a part to the capacity.
    """
    lam, mu, beta = thermoelasticity.plane_strain(young, poisson, expansion)
    capacity = capacity + reference * beta**2 / (lam + 2 * mu)
    material = thermoelasticity.plane_stress(young, poisson, expansion)
    return material, (capacity, conductivity, reference)


def solve(space, material, heat, times, loading, heating, before=None):
    """Nodal displacements (n_times, n_nodes, 2) and temperatures (n_times, n_nodes).

    loading holds the arguments that elasticity.solve takes after the material, and heating those
    that poisson.solve takes after the space. Their functions have the time as third argument. The
    flux is the conductivity times the normal derivative of T.

    At times[0] the loads act suddenly on the state before, which is a pair of a displacement and
    a temperature and zero if it is missing. In this instant no heat can flow, not even from a
    wall. The given temperatures and the flux therefore only act from then on. Every further step
    is one of the backward Euler method.
    """
    if np.any(np.diff(times) <= 0):
        raise ValueError("the times have to increase")
    (lam, mu, beta), (capacity, conductivity, reference) = material, heat
    n, dilation = len(space.nodes), divergence(space)
    balance = sparse.hstack([elasticity.stiffness(space, (lam, mu)), -beta * dilation.T])
    content = sparse.hstack([reference * beta * dilation, capacity * mass(space)], format="csr")
    conduction = sparse.hstack([sparse.csr_array((n, 2 * n)), conductivity * stiffness(space)])

    state = np.zeros(3 * n) if before is None else np.concatenate([np.ravel(f) for f in before])
    states, length = [], None
    for step, time in zip(np.diff(times, prepend=times[0]), times, strict=True):
        forces, held, displacements = elasticity.conditions(space, *at(time, loading))
        heats, walls, temperatures = poisson.conditions(space, *at(time, heating))
        if not states:
            walls, temperatures = walls[:0], temperatures[:0]
        # Steps of equal length can differ by round-off. They share the same factors.
        if length is None or abs(step - length) > 1e-9 * step:
            length = step
            matrix = sparse.vstack([balance, content + length * conduction], format="csr")
            solve_step = factorize(matrix, np.concatenate([held, 2 * n + walls]))
        right_side = np.concatenate([forces, content @ state + length * heats])
        state = solve_step(right_side, np.concatenate([displacements, temperatures]))
        states.append(state)
    displacement, temperature = np.split(np.array(states), [2 * n], axis=1)
    return displacement.reshape(-1, n, 2), temperature


def at(time, data):
    """The same arguments with functions of x and y alone, which have the values of this time."""

    def freeze(function):
        return lambda x, y: function(x, y, time)

    return [freeze(entry) if callable(entry) else entry for entry in data]
