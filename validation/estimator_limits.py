"""Cases in which the estimated error is too small or far too large.

The theory of the estimator assumes that the solution is zero on the Dirichlet boundary. Its
constants depend on the angles of the triangles, and its upper bound holds only for the error in the
whole domain. Each of the three cases goes beyond one of these limits.
"""

from itertools import islice

import corner_singularity
import numpy as np
import records

from adaptfem.errors import h1_seminorm_error
from adaptfem.estimator import estimate
from adaptfem.lagrange import Space
from adaptfem.mesh import Mesh, l_shape, unit_square
from adaptfem.poisson import solve
from adaptfem.quadrature import triangle_rule

# The degree of the elements, the source, the solution and its gradient. The first solution for each
# degree needs no source. The second one changes only in the direction in which the triangles are
# thin, which is what stretched triangles are normally used for.
STRETCHED = {
    "P1, $u = x^2 - y^2$": (
        1,
        lambda x, y: 0,
        lambda x, y: x**2 - y**2,
        lambda x, y: (2 * x, -2 * y),
    ),
    "P1, $u = y^2$": (1, lambda x, y: -2, lambda x, y: y**2, lambda x, y: (0, 2 * y)),
    "P2, $u = x^3 - 3 x y^2$": (
        2,
        lambda x, y: 0,
        lambda x, y: x**3 - 3 * x * y**2,
        lambda x, y: (3 * x**2 - 3 * y**2, -6 * x * y),
    ),
    "P2, $u = y^3$": (2, lambda x, y: -6 * y, lambda x, y: y**3, lambda x, y: (0, 3 * y**2)),
}


def measure(space, source, solution, gradient):
    u = solve(space, source, solution)
    return {
        "h1_error": h1_seminorm_error(space, u, gradient),
        "estimate": np.sqrt(estimate(space, u, source).sum()),
    }


def boundary_values():
    """Values on the unit square that are zero at every node of the coarsest meshes."""
    w = 8 * np.pi

    def solution(x, y):
        return np.sin(w * x) * np.exp(-w * y)

    def gradient(x, y):
        return w * np.cos(w * x) * np.exp(-w * y), -w * solution(x, y)

    return {
        f"P{degree}": [
            {"squares_per_side": n}
            | measure(Space(unit_square(n), degree), lambda x, y: 0, solution, gradient)
            for n in (4, 8, 16, 32, 64)
        ]
        for degree in (1, 2)
    }


def stretched_triangles():
    """The unit square with 16 by 16 squares, compressed in y by the aspect ratio."""
    mesh, results = unit_square(16), {}
    for name, (degree, *problem) in STRETCHED.items():
        results[name] = []
        for ratio in (1, 3, 10, 30, 100):
            space = Space(Mesh(mesh.points * (1, 1 / ratio), mesh.triangles), degree)
            results[name].append({"aspect_ratio": ratio} | measure(space, *problem))
    return results


def part_of_the_domain():
    """Uniform meshes of the L-shaped domain, without the square |x|, |y| < 1/2 at the corner."""
    results = {}
    for degree in (1, 2):
        sequence = corner_singularity.refine_everywhere(
            Space(l_shape(2), degree), corner_singularity.solve_and_estimate
        )
        rows = results[f"P{degree}"] = []
        for space, u, indicators in islice(sequence, 5):
            # The sides of that square are edges of every mesh, so the part is always the same.
            centers = space.mesh.points[space.mesh.triangles].mean(axis=1)
            outside = np.abs(centers).max(axis=1) > 0.5
            rows.append(
                {
                    "triangles": len(space.mesh.triangles),
                    "h1_error": h1_error_on(outside, space, u, corner_singularity.gradient),
                    "estimate": np.sqrt(indicators[outside].sum()),
                }
            )
    return results


def h1_error_on(triangles, space, u, gradient):
    """Like h1_seminorm_error for a smooth solution, but only on some of the triangles."""
    points, weights = triangle_rule(2 * space.degree + 4)
    u_x, u_y = np.moveaxis(space.gradient(u, points, triangles), 2, 0)
    exact_x, exact_y = gradient(*np.moveaxis(space.mesh.map(points, triangles), 2, 0))
    squares = ((u_x - exact_x) ** 2 + (u_y - exact_y) ** 2) @ weights
    return np.sqrt(np.sum(2 * space.mesh.areas[triangles] * squares))


def study():
    return {
        "boundary_values": boundary_values(),
        "stretched_triangles": stretched_triangles(),
        "part_of_the_domain": part_of_the_domain(),
    }


if __name__ == "__main__":
    # Nothing in this study is random, so there is no seed.
    records.write("estimator_limits", None, study())
