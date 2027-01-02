"""A hollow cylinder that is warmer inside than outside, against the exact thermal stress.

The temperature falls from 1 at the radius 1 to 0 at the radius 2, and both surfaces are free of
traction. A long cylinder that cannot stretch along its axis is in plane strain. Its stress and
displacement are equations (28), (29) and (33) in T. A. Jaeger, Lecture Note M-11, in the course
https://ocw.mit.edu/courses/22-314j-structural-mechanics-in-nuclear-power-technology-fall-2006/.
A thin disk of the same shape is in plane stress. Its solution and the temperature are from section
5 of the chapter on thermoelasticity in
https://archive.nptel.ac.in/content/storage2/courses/105108072/mod03/hyperlink-4.pdf.
"""

import numpy as np
import records

from adaptfem import poisson
from adaptfem.elasticity import component
from adaptfem.errors import energy_error, h1_seminorm_error, l2_error
from adaptfem.estimator import VERTICES, estimate, estimate_thermoelastic
from adaptfem.lagrange import Space
from adaptfem.mesh import Mesh, grid
from adaptfem.thermoelasticity import plane_strain, plane_stress, solve, stress

CASES = {"plane strain": plane_strain, "plane stress": plane_stress}
SURFACES = {"inside": 1, "outside": 2}
EDGES = 4, 8, 16, 32, 64


def exact_temperature(x, y):
    return 1 - np.log2(np.hypot(x, y))


def exact_slopes(x, y):
    factor = -1 / np.log(2) / (x**2 + y**2)
    return factor * x, factor * y


def heat_inside(q):
    """The integral of temperature times radius from the inner surface to the radius sqrt(q)."""
    return (q - 1) / 2 + (q - 1) / 4 / np.log(2) - q * np.log2(q) / 4


def problem(case, ratio=0.3):
    """The material, the exact displacement, and the exact stress with the components xx, yy, xy.

    Young's modulus and the coefficient of expansion are 1. The edges at the inner surface lie
    inside its circle, where the same formulas continue the solution.
    """
    # The factors of the stress and of both parts of the displacement.
    for_stress, first, second = {
        "plane strain": np.array([1, 1 + ratio, (1 + ratio) * (1 - 2 * ratio)]) / (1 - ratio),
        "plane stress": np.array([1, 1 + ratio, 1 - ratio]),
    }[case]
    total = heat_inside(4) / 3

    def exact_displacement(x, y):
        q = x**2 + y**2
        per_radius = (first * heat_inside(q) + (second * q + first) * total) / q
        return per_radius * x, per_radius * y

    def exact_stress(x, y):
        q = x**2 + y**2
        radial = for_stress * ((q - 1) * total - heat_inside(q)) / q
        hoop = for_stress * (((q + 1) * total + heat_inside(q)) / q - exact_temperature(x, y))
        difference = (radial - hoop) / q
        return hoop + difference * x**2, hoop + difference * y**2, difference * x * y

    return CASES[case](1, ratio, 1), exact_displacement, exact_stress


def quarter_ring(n):
    """A mesh of one quarter with n edges along each surface and n / 2 from one to the other."""
    points, triangles = grid(2 * np.arange(n // 2 + 1) / n, np.arange(n + 1) / n)
    outwards, around = points.T
    # Written with sines only, these are exactly 0 on the lines of symmetry.
    directions = np.sin(np.pi / 2 * np.stack([1 - around, around], axis=1))
    return Mesh(2 ** outwards[:, None] * directions, triangles)


def constant_temperature(x, y):
    return 1.0 * (np.hypot(x, y) < 1.5)


def zero(x, y):
    return 0, 0


def traction_of(exact_stress, n):
    """The traction of the exact stress on the straight edges at both surfaces."""
    angle = np.pi / 2 / n

    def traction(x, y):
        # The normal of an edge points in the direction of its middle.
        middle = angle * (np.arctan2(y, x) // angle + 0.5)
        outwards = np.sign(np.hypot(x, y) - 1.5) * (x > 0) * (y > 0)
        c, s = outwards * np.cos(middle), outwards * np.sin(middle)
        xx, yy, xy = exact_stress(x, y)
        return xx * c + xy * s, xy * c + yy * s

    return traction


def solution(n, degree, material, wall=constant_temperature, traction=zero):
    """The space, the displacement, the temperature, and the estimated error of the stress."""
    space = Space(quarter_ring(n), degree)
    given = space.mesh.boundary_edges_where
    # No heat flows across the lines of symmetry, and their points can only move along them.
    symmetry = given(lambda x, y: (x == 0) | (y == 0))
    heating = (lambda x, y: 0), wall, (lambda x, y: 0), symmetry
    temperature = poisson.solve(space, *heating)
    others = estimate(space, temperature, *heating)
    edges = given(lambda x, y: x > 0), given(lambda x, y: y > 0)
    data = material, temperature, zero, zero, traction, edges
    u = solve(space, *data)
    indicators = estimate_thermoelastic(space, u, *data, temperature_indicators=others)
    return space, u, temperature, np.sqrt(indicators.sum())


def hoop_stress(exact, space, u, temperature, radius, stress=stress):
    """The hoop stress at the point of a surface where it is farthest from the exact one.

    At every point it is the mean over the triangles around this point.
    """
    material, _, exact_stress = exact
    corners = space.mesh.points[space.mesh.triangles]
    at_surface = np.isclose(np.hypot(*np.moveaxis(corners, 2, 0)), radius, rtol=0, atol=1e-12)
    triangles, vertex = np.nonzero(at_surface)
    values = stress(space, u, material, temperature, VERTICES, triangles)
    (xx, xy), (_, yy) = np.moveaxis(values[np.arange(len(vertex)), vertex], 0, 2)
    x, y = corners[at_surface].T / radius
    _, point = np.unique(y, return_inverse=True)
    hoop = np.bincount(point, y**2 * xx + x**2 * yy - 2 * x * y * xy) / np.bincount(point)
    return hoop[np.argmax(abs(hoop - exact_stress(radius, 0)[1]))]


def measure(n, exact, space, u, temperature, estimated):
    """Errors divided by the size of the exact solution, and the hoop stress at both surfaces."""
    material, exact_displacement, exact_stress = exact

    def errors(u, temperature):
        both = [l2_error(space, u[:, c], component(exact_displacement, c)) for c in (0, 1)]
        return {
            "temperature_l2_error": l2_error(space, temperature, exact_temperature),
            "temperature_h1_error": h1_seminorm_error(space, temperature, exact_slopes),
            "displacement_l2_error": np.hypot(*both),
            "energy_error": energy_error(space, u, material, exact_stress, None, temperature),
        }

    size = errors(0 * u, 0 * temperature)
    relative = {
        f"relative_{name}": error / size[name] for name, error in errors(u, temperature).items()
    }
    relative["relative_estimate"] = estimated / size["energy_error"]
    hoop = {
        f"hoop_stress_{name}": hoop_stress(exact, space, u, temperature, radius)
        for name, radius in SURFACES.items()
    }
    # With n doubled, the arc of every edge is half as long, but the longest edge not quite.
    return {"h": np.pi / 2 / n, "edges_inside": n} | relative | hoop


def compare(exact, edges):
    """The exact hoop stress, and the results of P1 and P2 on a sequence of meshes."""
    material, _, exact_stress = exact
    hoop = {f"hoop_stress_{name}": exact_stress(r, 0)[1] for name, r in SURFACES.items()}
    rows = {f"P{k}": [measure(n, exact, *solution(n, k, material)) for n in edges] for k in (1, 2)}
    return {"exact": hoop} | rows


def with_exact_temperature(tractions):
    """The results of P2 in plane strain with the exact temperature along the straight edges."""
    material, _, exact_stress = exact = problem("plane strain")
    return [
        measure(n, exact, *solution(n, 2, material, exact_temperature, tractions(exact_stress, n)))
        for n in EDGES
    ]


def study():
    return {
        "cases": {case: compare(problem(case), EDGES) for case in CASES},
        "surfaces": {
            "exact temperature": with_exact_temperature(lambda exact_stress, n: zero),
            "exact temperature and traction": with_exact_temperature(traction_of),
        },
    }


if __name__ == "__main__":
    records.write("hollow_cylinder", None, study())
