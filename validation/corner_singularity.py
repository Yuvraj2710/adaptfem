"""Uniform and adaptive refinement on the L-shaped domain, where the solution is singular.

The solution solves the Laplace equation. Its values are given on the whole boundary, and its
gradient is unbounded at the corner (0, 0).

Source: W. F. Mitchell, A Collection of 2D Elliptic Problems for Testing Adaptive Algorithms, NISTIR
7668, 2010, section 2.2, with the angle omega = 3 pi / 2.
"""

import numpy as np
import records

from adaptfem.adaptivity import adapt
from adaptfem.errors import h1_seminorm_error
from adaptfem.estimator import estimate
from adaptfem.lagrange import Space
from adaptfem.mesh import l_shape, refine_uniformly
from adaptfem.poisson import solve

CORNER = 0.0, 0.0
# The error should fall like N^-r, where N is the number of unknowns. On uniform meshes the corner
# limits r for every degree. Adaptive meshes should reach the rate for smooth solutions.
RATES = {"uniform": {"P1": 1 / 3, "P2": 1 / 3}, "adaptive": {"P1": 1 / 2, "P2": 1}}


def angle(x, y):
    """The angle from the positive x axis, which grows from 0 to 3 pi / 2 through the domain."""
    return np.arctan2(y, x) % (2 * np.pi)


def solution(x, y):
    return np.hypot(x, y) ** (2 / 3) * np.sin(2 / 3 * angle(x, y))


def gradient(x, y):
    # The solution is the imaginary part of z^(2/3), so this follows from the complex derivative.
    size = 2 / 3 * np.hypot(x, y) ** (-1 / 3)
    return -size * np.sin(angle(x, y) / 3), size * np.cos(angle(x, y) / 3)


def solve_and_estimate(space):
    u = solve(space, lambda x, y: 0, solution)
    return u, estimate(space, u, lambda x, y: 0, solution)


def refine_everywhere(space, solve):
    """The counterpart of adapt without an estimator."""
    while True:
        yield space, *solve(space)
        space = Space(refine_uniformly(space.mesh), space.degree)


def measure(space, u, indicators):
    fixed = np.unique(space.edge_nodes[space.mesh.boundary_edges])
    error, size = (h1_seminorm_error(space, v, gradient, CORNER) for v in (u, 0 * u))
    return {
        "triangles": len(space.mesh.triangles),
        "unknowns": len(space.nodes) - len(fixed),
        "h1_error": error,
        "relative_h1_error": error / size,
        "estimate": np.sqrt(indicators.sum()),
    }


def run(refine, degree, most_unknowns):
    """Spaces and errors on a sequence that ends with the first mesh above this many unknowns."""
    for solved in refine(Space(l_shape(2), degree), solve_and_estimate):
        row = measure(*solved)
        yield solved[0], row
        if row["unknowns"] > most_unknowns:
            return


def study():
    return {
        name: {f"P{k}": [row for _, row in run(refine, k, 40_000)] for k in (1, 2)}
        for name, refine in {"uniform": refine_everywhere, "adaptive": adapt}.items()
    }


def meshes():
    """Two adapted meshes that are small enough for a picture."""
    results = {}
    for k in (1, 2):
        *_, (space, row) = run(adapt, k, 400)
        results[f"P{k}"] = {
            "unknowns": row["unknowns"],
            "points": space.mesh.points.ravel().tolist(),
            "triangles": space.mesh.triangles.ravel().tolist(),
        }
    return results


def rate(rows):
    """The exponent r of an error ~ N^-r, fitted to all meshes with more than 1000 unknowns."""
    n, error = np.array([(r["unknowns"], r["h1_error"]) for r in rows if r["unknowns"] > 1000]).T
    return -np.polyfit(np.log(n), np.log(error), 1)[0]


if __name__ == "__main__":
    # Nothing in this study is random, so there is no seed.
    records.write("corner_singularity", None, study())
    records.write("corner_meshes", None, meshes())
