"""The deflection of a cantilever beam, against beam theory and the exact solution.

The beam is the thin plate 0 < x < L, -D/2 < y < D/2. It is held at x = 0 and bent by a force at
x = L. The exact solution for plane stress is that of Timoshenko and Goodier, Theory of Elasticity,
as printed in equations (40) and (41) of https://arxiv.org/abs/1308.0802.
"""

import numpy as np
import records

from adaptfem.elasticity import plane_stress, solve
from adaptfem.errors import energy_error
from adaptfem.lagrange import Space
from adaptfem.mesh import Mesh, grid

YOUNG, POISSON, DEPTH, FORCE = 1.0, 0.3, 1.0, 1.0
INERTIA = DEPTH**3 / 12
MATERIAL = plane_stress(YOUNG, POISSON)


def exact_solution(length):
    """The displacement, and the stress with the components xx, yy and xy."""

    def displacement(x, y):
        along = y * ((6 * length - 3 * x) * x + (2 + POISSON) * (y**2 - DEPTH**2 / 4))
        down = (4 + 5 * POISSON) * DEPTH**2 * x / 4 + (3 * length - x) * x**2
        down = down + 3 * POISSON * y**2 * (length - x)
        scale = FORCE / (6 * YOUNG * INERTIA)
        return scale * along, -scale * down

    def stress(x, y):
        shear = -FORCE / (2 * INERTIA) * (DEPTH**2 / 4 - y**2)
        return FORCE * (length - x) * y / INERTIA, 0 * x, shear

    return displacement, stress


def deflection(length):
    """The exact deflection at the middle of the loaded end."""
    displacement, _ = exact_solution(length)
    return -displacement(length, 0)[1]


def beam_theory(length):
    return FORCE * length**3 / (3 * YOUNG * INERTIA)


def bending_energy_of_p1(a, b):
    """The energy of pure bending if P1 follows it at the nodes, divided by the exact energy.

    The mesh consists of rectangles, each cut into two triangles. Their sides are a along the beam
    and b over the depth, as fractions of the depth.
    """
    # Apart from a factor, the displacement is (-x y, (x^2 + nu y^2) / 2). It has no shear strain,
    # but the function in P1 with the same nodal values has the shear strain a / 2 or -a / 2. The
    # last term comes from the strain along the beam, which is constant on every triangle.
    return 1 + 3 / (2 * (1 + POISSON)) * a**2 + (3 / (1 - POISSON**2) - 1) * b**2


def measure(length, m, n, degree):
    """Bend a beam that is divided into m rectangles along its length and n over its depth."""
    x, y = np.linspace(0, length, m + 1), np.linspace(-DEPTH / 2, DEPTH / 2, n + 1)
    space = Space(Mesh(*grid(x, y)), degree)
    displacement, stress = exact_solution(length)

    def traction(x, y):
        # At x = L the normal stress is zero. On the two long sides the shear stress is zero too.
        return 0 * x, stress(x, y)[2]

    sides = space.mesh.boundary_edges_where(lambda x, y: x > 0)
    u = solve(space, MATERIAL, lambda x, y: (0, 0), displacement, traction, (sides, sides))
    end = np.all(space.nodes == (length, 0), axis=1)
    error, size = (energy_error(space, v, MATERIAL, stress) for v in (u, 0 * u))
    return {
        "h": space.mesh.edge_lengths.max(),
        "rectangles_over_depth": n,
        "unknowns": 2 * int(np.sum(space.nodes[:, 0] > 0)),
        "deflection": -u[end, 1].item() / deflection(length),
        "relative_energy_error": error / size,
    }


def slender_beams(lengths):
    """Deflections divided by the exact one, on meshes whose triangles get longer with the beam."""
    rows = {"Beam theory": [beam_theory(length) / deflection(length) for length in lengths]}
    for degree, m, n in (2, 16, 2), (1, 16, 2), (1, 16, 4), (1, 32, 2):
        name = f"P{degree}, {m} by {n} rectangles"
        rows[name] = [measure(length, m, n, degree)["deflection"] for length in lengths]
        if (degree, m, n) == (1, 16, 2):
            sides = [(length / DEPTH / m, 1 / n) for length in lengths]
            rows[f"{name}, estimated"] = [1 / bending_energy_of_p1(a, b) for a, b in sides]
    return rows


def study():
    lengths = [2, 4, 8, 16, 32, 64]
    return {
        "slender_beams": {"lengths": lengths, "deflections": slender_beams(lengths)},
        "refinement": {f"P{k}": [measure(8, 8 * n, n, k) for n in (2, 4, 8, 16)] for k in (1, 2)},
    }


if __name__ == "__main__":
    records.write("cantilever", None, study())
