"""Uniform and adaptive refinement for elasticity on the L-shaped domain, with a singular stress.

The two sides at the corner (0, 0) are free of traction, the displacement is given on the others,
and there is no force. The stress is unbounded at the corner.

Sources: P. L. Lederer and R. Stenberg, Analysis of weakly symmetric mixed finite elements for
elasticity, https://arxiv.org/abs/2206.14610, section 7.1, for the displacement and the stress.
C. Carstensen and N. T. Tran, Locking-free hybrid high-order method for linear elasticity,
https://arxiv.org/abs/2404.02768, section 5.3, for the equations behind the two constants.
"""

from functools import partial

import numpy as np
import records
from refinement import refine_everywhere, run
from scipy.optimize import brentq

from adaptfem.adaptivity import adapt
from adaptfem.elasticity import plane_strain, solve
from adaptfem.errors import energy_error
from adaptfem.estimator import estimate_elastic
from adaptfem.lagrange import Space
from adaptfem.mesh import l_shape

CORNER = 0.0, 0.0
MATERIAL = plane_strain(1, 0.3)
# Half of the angle at the corner. The displacement grows like the power A of the distance from it.
HALF = 3 * np.pi / 4
A = brentq(lambda a: a * np.sin(2 * HALF) + np.sin(2 * a * HALF), 0.5, 0.6, xtol=1e-15)
Q = -np.cos((A - 1) * HALF) / np.cos((A + 1) * HALF)
# The error should fall like N^-r, where N is the number of unknowns. On uniform meshes the corner
# limits r for every degree. Adaptive meshes should reach the rate for smooth solutions.
RATES = {"uniform": {"P1": A / 2, "P2": A / 2}, "adaptive": {"P1": 1 / 2, "P2": 1}}
FRACTIONS = 0.3, 0.5, 0.7


def polar(x, y):
    """Distance from the corner, and angle from the axis of symmetry, which points to (-1, 1)."""
    return np.hypot(x, y), np.arctan2(-x - y, y - x)


def displacement(x, y, material=MATERIAL):
    lam, mu = material
    r, angle = polar(x, y)
    size, kappa, q = r**A / (2 * mu), (lam + 3 * mu) / (lam + mu), Q * (A + 1)
    along = size * ((kappa - q) * np.cos(A * angle) - A * np.cos((A - 2) * angle))
    across = size * ((kappa + q) * np.sin(A * angle) + A * np.sin((A - 2) * angle))
    # These are the components along the axis of symmetry and across it, turned to x and y.
    return -(along + across) / np.sqrt(2), (along - across) / np.sqrt(2)


def exact_stress(x, y):
    """The components xx, yy and xy, which do not depend on the material."""
    r, angle = polar(x, y)
    size, q = A * r ** (A - 1), Q * (A + 1)
    along = size * ((2 - q) * np.cos((A - 1) * angle) - (A - 1) * np.cos((A - 3) * angle))
    across = size * ((2 + q) * np.cos((A - 1) * angle) + (A - 1) * np.cos((A - 3) * angle))
    shear = size * ((A - 1) * np.sin((A - 3) * angle) + q * np.sin((A - 1) * angle))
    mean = (along + across) / 2
    return mean + shear, mean - shear, (across - along) / 2


def on_the_free_sides(x, y):
    return np.maximum(abs(x), abs(y)) < 1


def solve_and_estimate(space):
    def zero(x, y):
        return 0, 0

    free = space.mesh.boundary_edges_where(on_the_free_sides)
    data = MATERIAL, zero, displacement, zero, (free, free)
    u = solve(space, *data)
    return u, estimate_elastic(space, u, *data)


def measure(space, u, indicators):
    fixed = space.mesh.boundary_edges_except(space.mesh.boundary_edges_where(on_the_free_sides))
    nodes = np.unique(space.edge_nodes[fixed])
    error, size = (energy_error(space, v, MATERIAL, exact_stress, CORNER) for v in (u, 0 * u))
    return {
        "triangles": len(space.mesh.triangles),
        "unknowns": 2 * (len(space.nodes) - len(nodes)),
        "relative_energy_error": error / size,
        "relative_estimate": np.sqrt(indicators.sum()) / size,
    }


def refined(refine, k, most_unknowns):
    return run(refine(Space(l_shape(2), k), solve_and_estimate), measure, most_unknowns)


def study():
    refinements = {"uniform": refine_everywhere}
    for fraction in FRACTIONS:
        refinements[f"adaptive, {fraction}"] = partial(adapt, fraction=fraction)
    return {
        name: {f"P{k}": [row for _, row in refined(refine, k, 40_000)] for k in (1, 2)}
        for name, refine in refinements.items()
    }


if __name__ == "__main__":
    records.write("elastic_corner", None, study())
