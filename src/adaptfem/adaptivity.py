"""Doerfler marking."""

import numpy as np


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
