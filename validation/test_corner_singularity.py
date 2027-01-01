import numpy as np
import pytest
import records
from corner_singularity import CORNER, RATES, gradient, meshes, solution, study
from refinement import rate

from adaptfem.assembly import boundary_load, stiffness
from adaptfem.errors import h1_seminorm_error
from adaptfem.lagrange import Space
from adaptfem.mesh import bisect, l_shape
from adaptfem.poisson import solve


@pytest.fixture
def inside():
    """Points that are more than 0.1 away from the boundary of the domain and from the corner."""
    random = np.random.default_rng(0)
    turn, radius = random.uniform(0.3, 1.5 * np.pi - 0.3, 100), random.uniform(0.4, 0.9, 100)
    return radius * np.cos(turn), radius * np.sin(turn)


def test_solution_is_harmonic(inside):
    # The mean of a harmonic function over a circle is its value at the center.
    x, y = inside
    turn = np.linspace(0, 2 * np.pi, 64, endpoint=False)[:, None]
    circles = solution(x + 0.1 * np.cos(turn), y + 0.1 * np.sin(turn))
    assert np.allclose(circles.mean(axis=0), solution(x, y), rtol=0, atol=1e-12)


def test_solution_is_zero_only_on_the_sides_at_the_corner(inside):
    s = np.linspace(0, 1, 11)
    assert np.allclose(solution(s, 0 * s), 0, atol=1e-15)
    assert np.allclose(solution(0 * s, -s), 0, atol=1e-15)
    assert np.all(solution(*inside) > 0)


def test_gradient_against_differences(inside):
    x, y = inside
    step = 1e-5
    slope_x = (solution(x + step, y) - solution(x - step, y)) / (2 * step)
    slope_y = (solution(x, y + step) - solution(x, y - step)) / (2 * step)
    assert np.allclose(gradient(x, y), (slope_x, slope_y), rtol=0, atol=1e-9)


def refined_towards_the_corner(steps):
    mesh = l_shape(4)
    for _ in range(steps):
        at_corner = np.all(mesh.points[mesh.triangles] == CORNER, axis=2).any(axis=1)
        mesh = bisect(mesh, at_corner)
    return mesh


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("steps", [0, 10])
def test_integrated_error_against_boundary_integrals(steps, degree):
    """Integration by parts gives the same H1 error without an integral near the corner.

    The solution is harmonic, so its product with any function only needs its normal derivative.
    On the sides at the corner, both the solution and the discrete one are zero.
    """
    space = Space(refined_towards_the_corner(steps), degree)
    u = solve(space, lambda x, y: 0, solution)

    def flux(x, y):
        slope_x, slope_y = gradient(x, y)
        sides = [x == 1, x == -1, y == 1, y == -1]
        return np.select(sides, [slope_x, -slope_x, slope_y, -slope_y])

    outside = space.mesh.boundary_edges_where(lambda x, y: np.maximum(abs(x), abs(y)) == 1)
    energy = boundary_load(space, lambda x, y: flux(x, y) * solution(x, y), outside).sum()
    mixed = boundary_load(space, flux, outside) @ u
    expected = np.sqrt(energy - 2 * mixed + u @ (stiffness(space) @ u))
    assert h1_seminorm_error(space, u, gradient, CORNER) == pytest.approx(expected, rel=1e-5)


@pytest.fixture(scope="module")
def results():
    return study()


@pytest.mark.parametrize("refinement", RATES)
@pytest.mark.parametrize("element", ["P1", "P2"])
def test_rate(results, refinement, element):
    expected = RATES[refinement][element]
    assert rate(results[refinement][element], "h1_error") == pytest.approx(expected, abs=0.02)


@pytest.mark.parametrize("refinement", RATES)
@pytest.mark.parametrize("element", ["P1", "P2"])
def test_effectivity_index_stays_bounded(results, refinement, element):
    """The index stays within a factor of 1.6, while the error falls by a factor of 10 or more."""
    index = [row["estimate"] / row["h1_error"] for row in results[refinement][element]]
    assert max(index) < 1.6 * min(index)


def test_stored_results_are_reproduced(results):
    stored = records.read("corner_singularity")["data"]
    for refinement, elements in results.items():
        for element, rows in elements.items():
            for new, old in zip(rows, stored[refinement][element], strict=True):
                # Round-off differs between platforms, but changes the errors by less than this.
                assert new == pytest.approx(old, rel=1e-6)


def test_stored_meshes_are_reproduced():
    assert records.read("corner_meshes")["data"] == meshes()
