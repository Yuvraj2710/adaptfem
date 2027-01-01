"""Doerfler marking and the loop that solves, estimates, marks and refines."""

import numpy as np

from adaptfem.lagrange import Space
from adaptfem.mesh import bisect


def mark(indicators, fraction):
    """Numbers of the triangles with the largest indicators, which hold this fraction of the sum.

    There are as few as possible. The indicators are squares, so the fraction belongs to the square
    of the estimated error. Some authors apply it to the error itself.
    """
    largest_first = np.sort(indicators)[::-1]
    sums = np.cumsum(largest_first)
    last = np.searchsorted(sums, fraction * sums[-1])
    # Mirror images in a symmetric mesh have the same indicator up to round-off. They are marked
    # together, so that the mesh stays symmetric and does not depend on the computer.
    return np.flatnonzero(indicators >= (1 - 1e-6) * largest_first[last])


def adapt(space, solve, fraction=0.5, refine=bisect):
    """Solve, estimate, mark and refine again and again.

    solve(space) returns the nodal values of a solution and the squared error indicator of every
    triangle. Each round yields the space and both of them, and the caller decides when to stop.
    refine(mesh, marked) can do more than bisect, for example move new points onto a curved side.
    """
    while True:
        u, indicators = solve(space)
        yield space, u, indicators
        space = Space(refine(space.mesh, mark(indicators, fraction)), space.degree)
