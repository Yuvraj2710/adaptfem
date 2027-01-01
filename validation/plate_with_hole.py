"""A plate with a circular hole under tension, against the exact stress around the hole.

The stress is that of an infinite plate with a hole of radius 1 under the tension 1 along x. It was
found by G. Kirsch and is taken from equation (19) in D. Roylance, Closed-Form Solutions, MIT module
3.11, https://web.mit.edu/course/3/3.11/www/modules/airy.pdf. One quarter of a square around the
hole is computed. The exact stress gives the traction on its two outer sides.
"""

import numpy as np
import records
from refinement import last_mesh, run

from adaptfem.adaptivity import adapt
from adaptfem.elasticity import plane_stress, solve, stress
from adaptfem.errors import energy_error
from adaptfem.estimator import estimate_elastic
from adaptfem.lagrange import Space
from adaptfem.mesh import Mesh, bisect, grid, refine_uniformly

WIDTH = 4.0
MATERIAL = plane_stress(1, 0.3)


def exact_stress(x, y):
    """The components xx, yy and xy.

    The edges of the polygon that replaces the hole lie inside the circle, where the same formula
    continues the stress.
    """
    q, angle = 1 / (x**2 + y**2), np.arctan2(y, x)
    radial = (1 - q) / 2 + (1 + 3 * q**2 - 4 * q) / 2 * np.cos(2 * angle)
    hoop = (1 + q) / 2 - (1 + 3 * q**2) / 2 * np.cos(2 * angle)
    shear = -(1 - 3 * q**2 + 2 * q) / 2 * np.sin(2 * angle)
    c, s = np.cos(angle), np.sin(angle)
    xx = radial * c**2 + hoop * s**2 - 2 * shear * s * c
    yy = radial * s**2 + hoop * c**2 + 2 * shear * s * c
    return xx, yy, (radial - hoop) * s * c + shear * (c**2 - s**2)


def quarter_plate(n):
    """A mesh with n edges along the quarter of the hole and n from there to the outer sides."""
    points, triangles = grid(np.arange(n + 1) / n, np.arange(n + 1) / n)
    outwards, around = points.T
    # Written with sines only, these are exactly 0 on the lines of symmetry.
    directions = np.stack([1 - around, around], axis=1)
    hole, outside = np.sin(np.pi / 2 * directions), WIDTH * np.minimum(1, 2 * directions)
    # The distance between the points grows with the distance from the hole.
    share = (WIDTH**outwards - 1) / (WIDTH - 1)
    return Mesh(hole + share[:, None] * (outside - hole), triangles)


def onto_the_circle(mesh):
    """Move the new points on the edges of the polygon out to the circle."""
    radius = np.hypot(*mesh.points.T)[:, None]
    return Mesh(np.where(radius < 1, mesh.points / radius, mesh.points), mesh.triangles)


def solve_and_estimate(space):
    def zero(x, y):
        return 0, 0

    def traction(x, y):
        # The hole is free, and there is no shear stress along the lines of symmetry.
        xx, yy, xy = exact_stress(x, y)
        right, top = x == WIDTH, y == WIDTH
        return right * xx + top * xy, right * xy + top * yy

    # The points on a line of symmetry can only move along it.
    given = space.mesh.boundary_edges_where
    edges = given(lambda x, y: x > 0), given(lambda x, y: y > 0)
    data = MATERIAL, zero, zero, traction, edges
    u = solve(space, *data)
    return u, estimate_elastic(space, u, *data)


def stress_at(space, u, point):
    """The mean of the stresses in the triangles that have a vertex at this point."""
    vertices = space.mesh.points[space.mesh.triangles]
    triangles, vertex = np.nonzero(np.all(vertices == point, axis=2))
    values = stress(space, u, MATERIAL, np.array([(0, 0), (1, 0), (0, 1)]), triangles)
    return values[np.arange(len(triangles)), vertex].mean(axis=0)


def measure(space, u, indicators):
    mesh = space.mesh
    error, size = (energy_error(space, v, MATERIAL, exact_stress) for v in (u, 0 * u))
    radius = np.hypot(*mesh.points[mesh.edges[mesh.boundary_edges]].mean(axis=1).T)
    return {
        "h": mesh.edge_lengths.max(),
        "edges_at_hole": int(np.sum(radius < 1)),
        "unknowns": int(np.sum(space.nodes > 0)),
        "relative_energy_error": error / size,
        "relative_estimate": np.sqrt(indicators.sum()) / size,
        "stress_at_top": stress_at(space, u, (0, 1))[0, 0],
        "stress_at_side": stress_at(space, u, (1, 0))[1, 1],
    }


def refined(mesh, times, move=lambda mesh: mesh):
    """The mesh and its uniform refinements, where move is applied after each of them."""
    meshes = [mesh]
    for _ in range(times):
        meshes.append(move(refine_uniformly(meshes[-1])))
    return meshes


def adapted(k, most_unknowns):
    """Spaces and results of adaptive refinement, up to the first above this many unknowns."""

    def refine(mesh, marked):
        return onto_the_circle(bisect(mesh, marked))

    rounds = adapt(Space(quarter_plate(4), k), solve_and_estimate, refine=refine)
    return run(rounds, measure, most_unknowns)


def study():
    def rows(meshes, k):
        spaces = [Space(mesh, k) for mesh in meshes]
        return [measure(space, *solve_and_estimate(space)) for space in spaces]

    circle = refined(quarter_plate(4), 4, onto_the_circle)
    # Here the polygon with 8 edges is kept, so its corners become visible to the finer meshes.
    polygon = refined(circle[1], 3)
    return {
        "circle": {f"P{k}": rows(circle, k) for k in (1, 2)},
        "polygon": {"P2": rows(polygon, 2)},
        "adaptive": {f"P{k}": [row for _, row in adapted(k, 8000)] for k in (1, 2)},
    }


def meshes():
    """Two adapted meshes that are small enough for a picture."""
    return {f"P{k}": last_mesh(adapted(k, 600)) for k in (1, 2)}


if __name__ == "__main__":
    records.write("plate_with_hole", None, study())
    records.write("hole_meshes", None, meshes())
