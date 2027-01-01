"""Errors against an exact solution, integrated over every triangle."""

import numpy as np

from adaptfem.lagrange import basis
from adaptfem.quadrature import triangle_rule


def l2_error(space, u, exact):
    """The L2 norm of u - exact(x, y)."""
    points, weights = error_rule(space)
    values, _ = basis(space.degree, points)
    x, y = np.moveaxis(space.mesh.map(points), 2, 0)
    squares = (u[space.triangle_nodes] @ values - exact(x, y)) ** 2
    return np.sqrt(np.sum(2 * space.mesh.areas * (squares @ weights)))


def h1_seminorm_error(space, u, exact_gradient):
    """The L2 norm of grad(u) - exact_gradient(x, y), which returns the two components."""
    points, weights = error_rule(space)
    _, slopes = basis(space.degree, points)
    inverse = np.linalg.inv(space.mesh.jacobians)
    u_x, u_y = np.moveaxis(np.tensordot(u[space.triangle_nodes], slopes, axes=1) @ inverse, 2, 0)
    exact_x, exact_y = exact_gradient(*np.moveaxis(space.mesh.map(points), 2, 0))
    squares = (u_x - exact_x) ** 2 + (u_y - exact_y) ** 2
    return np.sqrt(np.sum(2 * space.mesh.areas * (squares @ weights)))


def error_rule(space):
    # For a smooth solution the squared error is a polynomial of degree 2k + 2 up to terms of
    # higher order in h. Two more degrees also integrate the first of those terms.
    return triangle_rule(2 * space.degree + 4)
