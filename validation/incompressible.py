"""Materials that are nearly incompressible, because Poisson's ratio is close to 1/2.

The displacement is zero on the boundary of the unit square, and its divergence is zero everywhere.
Its stress therefore does not depend on lambda, which grows without bound in plane strain.
"""

import numpy as np
import records
from poisson_convergence import JITTER, SEED

from adaptfem.elasticity import plane_strain, plane_stress, solve, stress
from adaptfem.errors import energy_error, stress_error
from adaptfem.estimator import estimate_elastic
from adaptfem.lagrange import Space
from adaptfem.mesh import refine_uniformly, unit_square

RATIOS = 0.3, 0.49, 0.499, 0.4999, 0.49999
CASES = {"plane strain": plane_strain, "plane stress": plane_stress}


def displacement(x, y):
    x, y = np.pi * x, np.pi * y
    return np.sin(x) ** 2 * np.sin(2 * y), -np.sin(2 * x) * np.sin(y) ** 2


def exact_solution(material):
    """The stress with the components xx, yy and xy, and the force that belongs to it."""
    _, mu = material

    def stress(x, y):
        # Without a divergence, this is 2 mu times the strain.
        x, y = np.pi * x, np.pi * y
        normal = np.sin(2 * x) * np.sin(2 * y)
        shear = np.sin(x) ** 2 * np.cos(2 * y) - np.cos(2 * x) * np.sin(y) ** 2
        return 2 * np.pi * mu * normal, -2 * np.pi * mu * normal, 2 * np.pi * mu * shear

    def force(x, y):
        # For the same reason, this is -mu times the Laplacian of the displacement.
        x, y = 2 * np.pi * x, 2 * np.pi * y
        along_x, along_y = np.sin(y) * (1 - 2 * np.cos(x)), -np.sin(x) * (1 - 2 * np.cos(y))
        return 2 * np.pi**2 * mu * along_x, 2 * np.pi**2 * mu * along_y

    return stress, force


def error_at_centers(mesh, stresses, exact_stress):
    """The error of the stresses at the centers of the triangles, divided by the exact ones there.

    Both are root mean squares in which every triangle counts with its area.
    """
    xx, yy, xy = exact_stress(*mesh.points[mesh.triangles].mean(axis=1).T)
    exact = np.moveaxis([[xx, xy], [xy, yy]], 2, 0)
    error, size = (mesh.areas @ np.sum(s**2, axis=(1, 2)) for s in (stresses - exact, exact))
    return np.sqrt(error / size)


def measure(mesh, degree, material):
    """The errors, divided by the same norms of the exact solution."""
    space = Space(mesh, degree)
    exact_stress, force = exact_solution(material)
    u = solve(space, material, force, displacement)
    energy, size = (energy_error(space, v, material, exact_stress) for v in (u, 0 * u))
    stresses = [stress_error(space, v, material, exact_stress) for v in (u, 0 * u)]
    at_centers = stress(space, u, material, np.full((1, 2), 1 / 3))[:, 0]
    estimate = np.sqrt(estimate_elastic(space, u, material, force, displacement).sum())
    return {
        "h": mesh.edge_lengths.max(),
        "relative_energy_error": energy / size,
        "relative_estimate": estimate / size,
        "relative_stress_error": stresses[0] / stresses[1],
        "relative_stress_error_at_centers": error_at_centers(mesh, at_centers, exact_stress),
    }


def study(refinements=3):
    """Errors for every ratio, on a sequence of meshes that ends with 32 squares per side."""
    meshes = [unit_square(4, JITTER["perturbed"], SEED)]
    for _ in range(refinements):
        meshes.append(refine_uniformly(meshes[-1]))
    return {
        case: {
            f"P{k}": {str(nu): [measure(mesh, k, law(1, nu)) for mesh in meshes] for nu in RATIOS}
            for k in (1, 2)
        }
        for case, law in CASES.items()
    }


if __name__ == "__main__":
    records.write("incompressible", SEED, study())
