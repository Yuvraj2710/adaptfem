from collections import defaultdict

import numpy as np
import pytest

from adaptfem.mesh import Mesh, bisect, grid, l_shape, refine_uniformly, unit_square


def bisect_at_random(mesh, rounds):
    """Mark about a third of the triangles in every round."""
    random = np.random.default_rng(5)
    for _ in range(rounds):
        mesh = bisect(mesh, random.random(len(mesh.triangles)) < 1 / 3)
    return mesh


MESHES = {
    "two triangles": lambda: Mesh([(0, 0), (1, 0), (1, 1), (0, 1)], [(0, 1, 2), (0, 2, 3)]),
    "structured": lambda: unit_square(4),
    "perturbed": lambda: unit_square(4, jitter=0.25, seed=1),
    "refined": lambda: refine_uniformly(refine_uniformly(unit_square(3, jitter=0.25, seed=2))),
    "bisected": lambda: bisect_at_random(unit_square(3, jitter=0.25, seed=3), rounds=3),
}


@pytest.fixture(params=MESHES)
def mesh(request):
    return MESHES[request.param]()


def test_euler_formula(mesh):
    # The outer face is not counted, so the formula gives 1 for a domain without holes.
    assert len(mesh.points) - len(mesh.edges) + len(mesh.triangles) == 1


def test_areas_add_up_to_the_domain(mesh):
    assert mesh.areas.sum() == pytest.approx(1, rel=1e-12)


def test_edge_adjacency_against_a_slow_search(mesh):
    neighbours = defaultdict(list)
    for number, triangle in enumerate(mesh.triangles.tolist()):
        for i in range(3):
            edge = tuple(sorted(triangle[:i] + triangle[i + 1 :]))
            neighbours[edge].append(number)
            assert tuple(mesh.edges[mesh.triangle_edges[number, i]]) == edge

    assert len(neighbours) == len(mesh.edges)
    for edge, triangles in zip(mesh.edges.tolist(), mesh.edge_triangles.tolist(), strict=True):
        assert sorted(t for t in triangles if t >= 0) == neighbours[tuple(edge)]


def test_only_edges_on_the_boundary_have_one_triangle(mesh):
    x, y = mesh.points[mesh.edges].mean(axis=1).T
    on_boundary = np.isclose(x * (1 - x) * y * (1 - y), 0)
    assert np.array_equal(np.flatnonzero(on_boundary), mesh.boundary_edges)
    assert np.all(mesh.edge_triangles[~on_boundary] >= 0)


def test_edge_lengths_of_two_triangles():
    lengths = MESHES["two triangles"]().edge_lengths
    assert sorted(lengths) == pytest.approx([1, 1, 1, 1, 2**0.5], rel=1e-15)


def test_map_takes_the_reference_vertices_to_the_vertices(mesh):
    corners = mesh.map(np.array([(0, 0), (1, 0), (0, 1)]))
    assert np.allclose(corners, mesh.points[mesh.triangles], rtol=0, atol=1e-15)


def test_boundary_edges_are_selected_by_their_midpoint():
    mesh = unit_square(4, jitter=0.25, seed=1)
    left = mesh.boundary_edges_where(lambda x, y: x == 0)
    assert len(left) == 4
    assert np.all(mesh.points[mesh.edges[left], 0] == 0)


def test_uniform_refinement_halves_every_triangle():
    coarse = unit_square(3, jitter=0.25, seed=3)
    fine = refine_uniformly(coarse)
    assert len(fine.points) == len(coarse.points) + len(coarse.edges)
    # The columns of a jacobian are the two edges that start at the first vertex. In the triangle
    # between the three midpoints they point the other way.
    halves = np.concatenate([coarse.jacobians / 2] * 3 + [-coarse.jacobians / 2])
    assert np.allclose(fine.jacobians, halves, rtol=0, atol=1e-15)


def test_bisection_splits_a_marked_triangle_into_four():
    coarse, marked = unit_square(4, jitter=0.25, seed=3), [3, 10, 17]
    fine = bisect(coarse, marked)
    centers = fine.points[fine.triangles].mean(axis=1)
    for t in marked:
        origin = coarse.points[coarse.triangles[t, 0]]
        x, y = np.linalg.solve(coarse.jacobians[t], (centers - origin).T)
        inside = (x > 0) & (y > 0) & (x + y < 1)
        assert fine.areas[inside] == pytest.approx([coarse.areas[t] / 4] * 4, rel=1e-12)


def test_bisection_of_one_triangle_stays_local():
    # The marked triangle becomes four. So that no node hangs, the one across its first edge becomes
    # two, each of the other two neighbours three, and the ones across the first edges of those two.
    coarse = unit_square(4)
    assert len(bisect(coarse, [5]).triangles) == len(coarse.triangles) + 3 + 1 + 2 * (2 + 1)


def test_bisection_gives_at_most_four_shapes():
    mesh = bisect_at_random(Mesh([(0, 0), (1, 0), (0.3, 0.8)], [(0, 1, 2)]), rounds=6)
    sides = np.sort(mesh.edge_lengths[mesh.triangle_edges], axis=1)
    shapes = np.unique((sides / np.sqrt(mesh.areas)[:, None]).round(9), axis=0)
    assert len(shapes) == 4


def test_right_angled_triangles_stay_similar():
    """This needs the right angle at the first vertex after both kinds of refinement."""
    mesh = bisect_at_random(refine_uniformly(unit_square(2)), rounds=3)
    sides = mesh.edge_lengths[mesh.triangle_edges]
    assert np.allclose(sides / sides[:, :1], [1, 0.5**0.5, 0.5**0.5], rtol=0, atol=1e-12)


def test_perturbed_mesh_depends_only_on_the_seed():
    assert np.array_equal(unit_square(4, 0.25, 7).points, unit_square(4, 0.25, 7).points)
    assert not np.array_equal(unit_square(4, 0.25, 7).points, unit_square(4, 0.25, 8).points)


def test_grid_of_rectangles():
    x, y = np.array([0, 1, 3, 4, 8]), np.array([-1, 0, 2])
    mesh = Mesh(*grid(x, y))
    # The legs of the two triangles in every rectangle, which meet at the first vertex.
    legs = np.sort(mesh.edge_lengths[mesh.triangle_edges[:, 1:]], axis=1)
    sides = np.sort([(a, b) for a in np.diff(x) for b in np.diff(y)] * 2, axis=1)
    assert sorted(legs.tolist()) == sorted(sides.tolist())
    assert mesh.areas.sum() == 8 * 3
    assert len(mesh.boundary_edges) == 2 * (4 + 2)


# In floating point 49 * (1 / 49) is not 1, so a side at the corner could miss the axis.
@pytest.mark.parametrize("n", [1, 3, 49])
def test_l_shape(n):
    mesh = l_shape(n)
    assert mesh.areas.sum() == pytest.approx(3, rel=1e-12)
    x, y = mesh.points[mesh.edges[mesh.boundary_edges]].mean(axis=1).T
    at_corner = ((x > 0) & (y == 0)) | ((x == 0) & (y < 0))
    outside = np.maximum(abs(x), abs(y)) == 1
    assert np.array_equal(at_corner, ~outside)
    assert at_corner.sum() == 2 * n and outside.sum() == 6 * n


@pytest.mark.parametrize(
    ("points", "triangles", "message"),
    [
        ([(0, 0), (1, 0), (0, 1)], [(0, 2, 1)], "counterclockwise"),
        ([(0, 0), (1, 0), (2, 0)], [(0, 1, 2)], "positive area"),
        ([(0, 0), (1, 0), (0, 1), (5, 5)], [(0, 1, 2)], "every point"),
        ([(0, 0), (1, 0), (0, 1)], [(0, 1, -1)], "points that exist"),
        (
            [(0, 0), (1, 0), (0, 1), (0, 2), (0, 3)],
            [(0, 1, 2), (0, 1, 3), (0, 1, 4)],
            "more than two",
        ),
    ],
)
def test_invalid_meshes_are_rejected(points, triangles, message):
    with pytest.raises(ValueError, match=message):
        Mesh(points, triangles)
