"""The Laplace equation on the L-shaped domain, whose solution is singular at the corner (0, 0).

Source: W. F. Mitchell, A Collection of 2D Elliptic Problems for Testing Adaptive Algorithms, NISTIR
7668, 2010, section 2.2, with the angle omega = 3 pi / 2. The solution is given on the boundary.
"""

import numpy as np

CORNER = 0.0, 0.0


def angle(x, y):
    """The angle from the positive x axis, which grows from 0 to 3 pi / 2 through the domain."""
    return np.arctan2(y, x) % (2 * np.pi)


def solution(x, y):
    return np.hypot(x, y) ** (2 / 3) * np.sin(2 / 3 * angle(x, y))


def gradient(x, y):
    # The solution is the imaginary part of z^(2/3), so this follows from the complex derivative.
    size = 2 / 3 * np.hypot(x, y) ** (-1 / 3)
    return -size * np.sin(angle(x, y) / 3), size * np.cos(angle(x, y) / 3)
