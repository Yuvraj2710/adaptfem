import numpy as np
import pytest

from adaptfem.lagrange import Space, basis, edge_basis
from adaptfem.mesh import unit_square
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


@pytest.mark.parametrize("degree", [1, 2])
def test_nodes_of_a_triangle_lie_where_the_basis_expects_them(degree):
    mesh = unit_square(3, jitter=0.25, seed=1)
    space = Space(mesh, degree)
    corners = mesh.points[mesh.triangles]
    expected = np.einsum("in,tix->tnx", basis(1, NODES[degree])[0], corners)
    assert np.allclose(space.nodes[space.triangle_nodes], expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize("degree", [1, 2])
def test_every_node_is_numbered_once(degree):
    mesh = unit_square(3)
    space = Space(mesh, degree)
    assert len(np.unique(space.nodes, axis=0)) == len(space.nodes)
    assert np.array_equal(np.unique(space.triangle_nodes), np.arange(len(space.nodes)))


@pytest.mark.parametrize("degree", [1, 2])
def test_nodes_of_an_edge_are_its_ends_and_its_midpoint(degree):
    mesh = unit_square(3, jitter=0.25, seed=1)
    space = Space(mesh, degree)
    ends = mesh.points[mesh.edges]
    expected = np.concatenate([ends, ends.mean(axis=1, keepdims=True)], axis=1)[:, : degree + 1]
    assert np.allclose(space.nodes[space.edge_nodes], expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize("degree", [1, 2])
def test_edge_basis_reproduces_a_polynomial_along_every_edge(degree):
    space, points = Space(unit_square(3, jitter=0.25, seed=1), degree), np.linspace(0, 1, 5)

    def polynomial(x, y):
        return (1 + 2 * x - 3 * y) ** degree

    edges = np.arange(len(space.mesh.edges))
    values = polynomial(*space.nodes.T)[space.edge_nodes] @ edge_basis(degree, points)
    expected = polynomial(*np.moveaxis(space.mesh.map_edges(points, edges), 2, 0))
    assert np.allclose(values, expected, rtol=0, atol=1e-14)


def test_other_degrees_are_rejected():
    with pytest.raises(ValueError, match="degree 1 and 2"):
        Space(unit_square(1), 3)
