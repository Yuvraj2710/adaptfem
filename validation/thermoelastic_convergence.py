"""Errors of P1 and P2 for a smooth displacement at a smooth temperature, which is computed first.

The temperature is the solution of poisson_convergence.py, from the same heat source and flux. The
displacement is that of elasticity_convergence.py, with the force and the traction that also balance
the thermal stress.
"""

import elasticity_convergence as elastic
import numpy as np
import poisson_convergence as heat
import records

from adaptfem import poisson
from adaptfem.errors import energy_error, l2_error
from adaptfem.lagrange import Space
from adaptfem.thermoelasticity import plane_strain, plane_stress, solve

MATERIALS = {"plane strain": plane_strain(1, 0.3, 1), "plane stress": plane_stress(1, 0.3, 1)}


def exact_solution(material):
    """The stress with the components xx, yy and xy, and the force that belongs to it."""
    lam, mu, beta = material
    elastic_stress, elastic_force = elastic.exact_solution((lam, mu))

    def stress(x, y):
        xx, yy, xy = elastic_stress(x, y)
        pressure = beta * heat.solution(x, y)
        return xx - pressure, yy - pressure, xy

    def force(x, y):
        return np.add(elastic_force(x, y), np.multiply(beta, heat.gradient(x, y)))

    return stress, force


def measure(mesh, degree, material):
    space = Space(mesh, degree)
    stress, force = exact_solution(material)

    def traction(x, y):
        _, yy, xy = stress(x, y)
        return xy, yy

    right = mesh.boundary_edges_where(lambda x, y: x == 1)
    temperature = poisson.solve(space, heat.source, heat.solution, heat.flux, right)
    top = mesh.boundary_edges_where(lambda x, y: y == 1)
    data = material, temperature, force, elastic.displacement, traction, (top, top)
    u = solve(space, *data)
    errors = [
        l2_error(space, u[:, c], lambda x, y, c=c: elastic.displacement(x, y)[c]) for c in (0, 1)
    ]
    return {
        "h": mesh.edge_lengths.max(),
        "nodes": len(space.nodes),
        "l2_error": np.hypot(*errors),
        "energy_error": energy_error(space, u, material, stress, temperature=temperature),
    }


if __name__ == "__main__":
    records.write("thermoelastic_convergence", heat.SEED, elastic.study(MATERIALS, measure))
