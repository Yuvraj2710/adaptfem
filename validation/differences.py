"""Derivatives by central differences, with which the tests check exact solutions."""

import numpy as np


def slopes(function, x, y, step=1e-5):
    """The derivatives of all components of function(x, y), first along x and then along y."""
    along_x = np.subtract(function(x + step, y), function(x - step, y)) / (2 * step)
    along_y = np.subtract(function(x, y + step), function(x, y - step)) / (2 * step)
    return along_x, along_y


def stress_of(displacement, material, x, y):
    """The stress of a displacement, with the components xx, yy and xy."""
    lam, mu = material
    (u_x, v_x), (u_y, v_y) = slopes(displacement, x, y)
    dilation = lam * (u_x + v_y)
    return dilation + 2 * mu * u_x, dilation + 2 * mu * v_y, mu * (u_y + v_x)


def force_of(stress, x, y):
    """The force that is in balance with a stress."""
    (xx_x, _, xy_x), (_, yy_y, xy_y) = slopes(stress, x, y)
    return -xx_x - xy_y, -xy_x - yy_y
