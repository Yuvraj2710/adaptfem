"""Runs with uniform or adaptive refinement, and the rate at which their errors fall."""

import numpy as np

from adaptfem.lagrange import Space
from adaptfem.mesh import refine_uniformly


def refine_everywhere(space, solve):
    """The counterpart of adapt without an estimator."""
    while True:
        yield space, *solve(space)
        space = Space(refine_uniformly(space.mesh), space.degree)


def run(rounds, measure, most_unknowns):
    """Spaces and what is measured on them, up to the first one above this many unknowns."""
    for solved in rounds:
        row = measure(*solved)
        yield solved[0], row
        if row["unknowns"] > most_unknowns:
            return


def last_mesh(spaces_and_rows):
    """The mesh at the end of a run, in the form in which it is stored for a picture."""
    *_, (space, row) = spaces_and_rows
    return {
        "unknowns": row["unknowns"],
        "points": space.mesh.points.ravel().tolist(),
        "triangles": space.mesh.triangles.ravel().tolist(),
    }


def rate(rows, error, least=1000):
    """The exponent r of an error ~ N^-r, fitted to all meshes with more unknowns than the least."""
    n, size = np.array([(r["unknowns"], r[error]) for r in rows if r["unknowns"] > least]).T
    return -np.polyfit(np.log(n), np.log(size), 1)[0]
