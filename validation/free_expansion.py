"""The stress that P1 and P2 find in a body that expands freely, where there should be none.

The temperature is x on the unit square. Without anything that hinders it, the body then takes the
displacement a ((x^2 - y^2) / 2, x y), where a is its strain per degree, and stays free of stress.
This displacement is given on the side x = 0 to hold the body. The other sides are free.
"""

import records
from elasticity_convergence import study
from poisson_convergence import SEED
from thermoelastic_convergence import MATERIALS

from adaptfem.errors import stress_error
from adaptfem.lagrange import Space
from adaptfem.thermoelasticity import solve


def measure(mesh, degree, material):
    space = Space(mesh, degree)
    lam, mu, beta = material
    strain = beta / (2 * lam + 2 * mu)

    def displacement(x, y):
        return strain * (x**2 - y**2) / 2, strain * x * y

    def zero(x, y):
        return 0, 0

    temperature = space.nodes[:, 0]
    free = mesh.boundary_edges_where(lambda x, y: x > 0)
    u = solve(space, material, temperature, zero, displacement, zero, (free, free))
    # The area is 1, and so are Young's modulus, the coefficient of expansion and the difference
    # between the highest and the lowest temperature. This is the root mean square in such units.
    size = stress_error(space, u, material, lambda x, y: (0, 0, 0), temperature=temperature)
    return {"h": mesh.edge_lengths.max(), "nodes": len(space.nodes), "stress": size}


if __name__ == "__main__":
    records.write("free_expansion", SEED, study(MATERIALS, measure))
