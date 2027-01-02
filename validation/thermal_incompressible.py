"""The heated hollow cylinder in plane strain, with a material that is nearly incompressible.

The pressure per degree in a body that cannot expand grows without bound as Poisson's ratio
approaches 1/2, but the exact stress of the cylinder does not. The hoop stress is also computed with
the whole temperature, to show why the code uses only a part of it.
"""

import numpy as np
import records
from hollow_cylinder import EDGES, hoop_stress, measure, problem, solution
from incompressible import RATIOS, error_at_centers

from adaptfem import elasticity
from adaptfem.errors import stress_error
from adaptfem.lagrange import basis
from adaptfem.thermoelasticity import stress


def stress_with_whole_temperature(space, u, material, temperature, points, triangles):
    """The stress if the temperature is not reduced to the degree of the strain."""
    lam, mu, beta = material
    values, _ = basis(space.degree, points)
    pressure = beta * temperature[space.triangle_nodes[triangles]] @ values
    elastic = elasticity.stress(space, u, (lam, mu), points, triangles)
    return elastic - pressure[:, :, None, None] * np.eye(2)


def measure_stress(n, exact, space, u, temperature, estimated):
    """Errors relative to the size of the exact stress, and the hoop stress relative to its own."""
    material, _, exact_stress = exact
    _, exact_hoop, _ = exact_stress(1, 0)
    row = measure(n, exact, space, u, temperature, estimated)
    error, size = (
        stress_error(space, factor * u, material, exact_stress, None, factor * temperature)
        for factor in (1, 0)
    )
    at_centers = stress(space, u, material, temperature, np.full((1, 2), 1 / 3))[:, 0]
    whole = hoop_stress(exact, space, u, temperature, 1, stress_with_whole_temperature)
    return {
        "h": row["h"],
        "relative_energy_error": row["relative_energy_error"],
        "relative_estimate": row["relative_estimate"],
        "relative_stress_error": error / size,
        "relative_stress_error_at_centers": error_at_centers(space.mesh, at_centers, exact_stress),
        "hoop_stress": row["hoop_stress_inside"] / exact_hoop,
        "hoop_stress_with_whole_temperature": whole / exact_hoop,
    }


def study():
    """Results for every ratio on the last two meshes of the cylinder."""
    exact = {str(ratio): problem("plane strain", ratio) for ratio in RATIOS}
    return {
        f"P{k}": {
            ratio: [measure_stress(n, e, *solution(n, k, e[0])) for n in EDGES[-2:]]
            for ratio, e in exact.items()
        }
        for k in (1, 2)
    }


if __name__ == "__main__":
    records.write("thermal_incompressible", None, study())
