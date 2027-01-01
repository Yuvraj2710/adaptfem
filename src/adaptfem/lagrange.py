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


def edge_basis(degree, points):
    """Values (n_basis, n_points) at points in [0, 1] along an edge, in the order of edge_nodes.

    The edge from (0, 0) to (1, 0) of the reference triangle stands for every edge. Apart from the
    functions of its two vertices and its midpoint, all others are zero along it.
    """
    values, _ = basis(degree, np.column_stack([points, 0 * points]))
    return values[[0, 1, 5][: degree + 1]]


class Space:
    """Continuous functions that are polynomials of degree 1 or 2 on every triangle.

    An unknown is the value of the function at a node. The vertices are numbered first, then the
    midpoints of the edges.

    nodes          (n_nodes, 2) coordinates
    triangle_nodes (n_triangles, 3 or 6) node numbers in the order of basis
    edge_nodes     (n_edges, 2 or 3) node numbers, the vertices and then the midpoint
    """

    def __init__(self, mesh, degree):
        if degree not in (1, 2):
            raise ValueError("only degree 1 and 2 are available")
        self.mesh, self.degree = mesh, degree
        self.nodes, self.triangle_nodes, self.edge_nodes = mesh.points, mesh.triangles, mesh.edges
        if degree == 2:
            first = len(mesh.points)
            self.nodes = np.vstack([mesh.points, mesh.points[mesh.edges].mean(axis=1)])
            self.triangle_nodes = np.hstack([mesh.triangles, first + mesh.triangle_edges])
            self.edge_nodes = np.column_stack([mesh.edges, first + np.arange(len(mesh.edges))])

    def gradient(self, u, points, triangles=slice(None)):
        """Gradients (n_triangles, n_points, 2) at reference points in all or some triangles."""
        _, slopes = basis(self.degree, points)
        local = np.tensordot(u[self.triangle_nodes[triangles]], slopes, axes=1)
        return local @ np.linalg.inv(self.mesh.jacobians[triangles])
