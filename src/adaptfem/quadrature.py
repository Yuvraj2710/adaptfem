"""Quadrature rules computed from Gauss rules for any degree."""

from functools import cache, wraps

import numpy as np
from scipy.special import roots_jacobi


def computed_once(rule):
    """A solution over time needs the same few rules thousands of times.

    All callers get the same arrays, so nobody may change them.
    """

    @cache
    @wraps(rule)
    def shared(*degree):
        arrays = rule(*degree)
        for array in arrays:
            array.setflags(write=False)
        return arrays

    return shared


@computed_once
def interval_rule(degree):
    """Points and weights on [0, 1] that integrate polynomials up to this degree exactly."""
    x, weights = np.polynomial.legendre.leggauss(degree // 2 + 1)
    return (1 + x) / 2, weights / 2


@computed_once
def triangle_rule(degree):
    """Points and weights on the triangle (0, 0), (1, 0), (0, 1), exact up to this total degree.

    The map (x, t) -> (x, (1 - x) t) turns the unit square into the triangle. Its factor 1 - x is
    the weight of a Gauss-Jacobi rule, so the product of two rules stays exact and needs no table.
    """
    s, weights_s = roots_jacobi(degree // 2 + 1, 1, 0)
    x, weights_x = (1 + s) / 2, weights_s / 4
    t, weights_t = interval_rule(degree)
    points = np.column_stack([np.repeat(x, len(t)), np.outer(1 - x, t).ravel()])
    return points, np.outer(weights_x, weights_t).ravel()


@computed_once
def corner_rule():
    """Points and weights on the same triangle for functions that are singular at (0, 0).

    Along a ray from the vertex such a function behaves like a power of the distance. The distance
    is replaced by q^3, which turns powers of its cube root into polynomials in q and makes other
    powers smoother.
    """
    q, weights = interval_rule(39)
    distance, t = q**3, q
    points = np.column_stack([np.outer(distance, 1 - t).ravel(), np.outer(distance, t).ravel()])
    return points, np.outer(3 * q**5 * weights, weights).ravel()
