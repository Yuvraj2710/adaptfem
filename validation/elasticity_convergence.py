"""True and estimated errors of P1 and P2 for the displacement (sin(pi x), cos(pi x)) exp(y).

The domain is the unit square. The traction is given on the side y = 1 and the displacement on the
other three.
"""

import numpy as np
import records
from poisson_convergence import JITTER, SEED

from adaptfem.elasticity import plane_strain, plane_stress, solve
from adaptfem.errors import energy_error, l2_error
from adaptfem.estimator import estimate_elastic
from adaptfem.lagrange import Space
from adaptfem.mesh import refine_uniformly, unit_square

MATERIALS = {"plane strain": plane_strain(1, 0.3), "plane stress": plane_stress(1, 0.3)}


def displacement(x, y):
    return np.sin(np.pi * x) * np.exp(y), np.cos(np.pi * x) * np.exp(y)


def exact_solution(material):
    """The stress with the components xx, yy and xy, and the force that belongs to it."""
    lam, mu = material

    def stress(x, y):
        # The derivatives are pi v, v, u and -pi u for the displacement (u, v).
        u, v = displacement(x, y)
        dilation = lam * (np.pi + 1) * v
        return dilation + 2 * mu * np.pi * v, dilation + 2 * mu * v, mu * (1 - np.pi) * u

    def force(x, y):
        # This is -mu times the Laplacian of (u, v), minus (lam + mu) grad((pi + 1) v).
        u, v = displacement(x, y)
        a, b = mu * (np.pi**2 - 1), (lam + mu) * (np.pi + 1)
        return (a + np.pi * b) * u, (a - b) * v

    return stress, force


def measure(mesh, degree, material):
    space = Space(mesh, degree)
    stress, force = exact_solution(material)

    def traction(x, y):
        _, yy, xy = stress(x, y)
        return xy, yy

    top = mesh.boundary_edges_where(lambda x, y: y == 1)
    data = material, force, displacement, traction, (top, top)
    u = solve(space, *data)
    errors = [l2_error(space, u[:, c], lambda x, y, c=c: displacement(x, y)[c]) for c in (0, 1)]
    return {
        "h": mesh.edge_lengths.max(),
        "nodes": len(space.nodes),
        "l2_error": np.hypot(*errors),
        "energy_error": energy_error(space, u, material, stress),
        "estimate": np.sqrt(estimate_elastic(space, u, *data).sum()),
    }


def study(materials=MATERIALS, measure=measure, refinements=4):
    """Errors on a sequence of meshes, each with half the mesh size of the one before."""
    results = {case: {} for case in materials}
    for name, jitter in JITTER.items():
        meshes = [unit_square(4, jitter, SEED)]
        for _ in range(refinements):
            meshes.append(refine_uniformly(meshes[-1]))
        for case, material in materials.items():
            rows = {f"P{k}": [measure(mesh, k, material) for mesh in meshes] for k in (1, 2)}
            results[case][name] = rows
    return results


if __name__ == "__main__":
    records.write("elasticity_convergence", SEED, study())
