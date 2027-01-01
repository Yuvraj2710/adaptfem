"""Lagrange elements of degree 1 and 2 on triangles."""

import numpy as np

from adaptfem.mesh import EDGE_VERTICES


def basis(degree, points):
    """Values (n_basis, n_points) and gradients (n_basis, n_points, 2) on the reference triangle.

    The reference triangle has the vertices (0, 0), (1, 0) and (0, 1). The functions belong to the
    three vertices and, for degree 2, then to the midpoints of the three local edges.
    """
    x, y = np.asarray(points).T
    bary = np.stack([1 - x - y, x, y])
    slopes = np.array([[-1, -1], [1, 0], [0, 1]])[:, None]
    if degree == 1:
        return bary, np.repeat(slopes, len(x), axis=1)

    j, k = EDGE_VERTICES.T
    values = np.vstack([bary * (2 * bary - 1), 4 * bary[j] * bary[k]])
    bary = bary[:, :, None]
    gradients = np.vstack(
        [(4 * bary - 1) * slopes, 4 * (bary[j] * slopes[k] + bary[k] * slopes[j])]
    )
    return values, gradients
