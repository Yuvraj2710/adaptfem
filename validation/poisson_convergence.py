"""Convergence of P1 and P2 for the Poisson equation with the smooth solution sin(pi x) exp(y).

The domain is the unit square. The flux is given on the side x = 1 and u on the other three.
"""

import numpy as np
import records

from adaptfem.errors import h1_seminorm_error, l2_error
from adaptfem.estimator import estimate
from adaptfem.lagrange import Space
from adaptfem.mesh import refine_uniformly, unit_square
from adaptfem.poisson import solve

SEED = 0
# All triangles of the structured mesh have the same shape. On the other mesh the points are moved
# at random before the first refinement, to show that the orders do not depend on that.
JITTER = {"structured": 0, "perturbed": 0.25}


def solution(x, y):
    return np.sin(np.pi * x) * np.exp(y)


def gradient(x, y):
    return np.pi * np.cos(np.pi * x) * np.exp(y), np.sin(np.pi * x) * np.exp(y)


def source(x, y):
    return (np.pi**2 - 1) * solution(x, y)


def flux(x, y):
    return gradient(x, y)[0]


def measure(mesh, degree):
    space = Space(mesh, degree)
    right_side = mesh.boundary_edges_where(lambda x, y: x == 1)
    u = solve(space, source, solution, flux, right_side)
    return {
        "h": mesh.edge_lengths.max(),
        "nodes": len(space.nodes),
        "l2_error": l2_error(space, u, solution),
        "h1_error": h1_seminorm_error(space, u, gradient),
        "estimate": np.sqrt(estimate(space, u, source, solution, flux, right_side).sum()),
    }


def study(refinements=5):
    """Errors on a sequence of meshes, each with half the mesh size of the one before."""
    results = {}
    for name, jitter in JITTER.items():
        meshes = [unit_square(4, jitter, SEED)]
        for _ in range(refinements):
            meshes.append(refine_uniformly(meshes[-1]))
        results[name] = {f"P{k}": [measure(mesh, k) for mesh in meshes] for k in (1, 2)}
    return results


def orders(rows, error, size="h"):
    """Measured orders of convergence between consecutive rows, in the mesh size or another one."""
    h, e = np.array([(row[size], row[error]) for row in rows]).T
    return np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])


if __name__ == "__main__":
    records.write("poisson_convergence", SEED, study())
