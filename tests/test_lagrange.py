import numpy as np
import pytest

from adaptfem.lagrange import basis
from adaptfem.quadrature import triangle_rule

VERTICES = np.array([(0, 0), (1, 0), (0, 1)])
MIDPOINTS = np.array([(0.5, 0.5), (0, 0.5), (0.5, 0)])
NODES = {1: VERTICES, 2: np.vstack([VERTICES, MIDPOINTS])}


@pytest.mark.parametrize("degree", [1, 2])
def test_basis_is_one_at_its_own_node_and_zero_at_the_others(degree):
    values, _ = basis(degree, NODES[degree])
    assert np.array_equal(values, np.eye(len(NODES[degree])))


@pytest.mark.parametrize("degree", [1, 2])
def test_gradients_match_a_complex_step(degree):
    # A complex step has no cancellation, so it gives the derivative to round-off.
    points, step = triangle_rule(4)[0], 1e-30
    _, gradients = basis(degree, points)
    for axis in range(2):
        shifted = points.astype(complex)
        shifted[:, axis] += 1j * step
        slope = basis(degree, shifted)[0].imag / step
        assert np.allclose(gradients[:, :, axis], slope, rtol=0, atol=1e-14)
