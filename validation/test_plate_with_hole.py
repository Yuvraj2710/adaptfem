import numpy as np
import pytest
import records
from differences import force_of
from plate_with_hole import (
    MATERIAL,
    WIDTH,
    adapted,
    exact_stress,
    meshes,
    onto_the_circle,
    quarter_plate,
    refined,
    stress_at,
    study,
)
from poisson_convergence import orders
from refinement import rate
from scipy.optimize import brentq

from adaptfem.lagrange import Space


@pytest.fixture(scope="module")
def results():
    return study()


def test_exact_stress():
    random = np.random.default_rng(0)
    radius, angle = random.uniform(1, 5, 100), random.uniform(0, 2 * np.pi, 100)
    c, s = np.cos(angle), np.sin(angle)
    x, y = radius * c, radius * s
    assert np.allclose(force_of(exact_stress, x, y), 0, atol=1e-8)
    # A displacement with this stress exists if the sum of the two normal stresses is harmonic. The
    # mean of a harmonic function over a circle is its value at the center.
    turn = np.linspace(0, 2 * np.pi, 64, endpoint=False)[:, None]
    xx, yy, _ = exact_stress(x + 0.1 * np.cos(turn), y + 0.1 * np.sin(turn))
    center_xx, center_yy, _ = exact_stress(x, y)
    assert np.allclose((xx + yy).mean(axis=0), center_xx + center_yy, rtol=0, atol=1e-13)
    # The hole is free of traction, and far away there is only the tension along x.
    xx, yy, xy = exact_stress(c, s)
    assert np.allclose([xx * c + xy * s, xy * c + yy * s], 0, atol=1e-14)
    assert np.allclose(exact_stress(1e5 * c, 1e5 * s), [[1], [0], [0]], rtol=0, atol=1e-9)
    assert exact_stress(0, 1) == pytest.approx((3, 0, 0), abs=1e-15)
    assert exact_stress(1, 0) == pytest.approx((0, -1, 0), abs=1e-15)


def test_mesh():
    n = 4
    for mesh in refined(quarter_plate(n), 3, onto_the_circle):
        x, y = mesh.points[mesh.edges[mesh.boundary_edges]].mean(axis=1).T
        sides = [x == 0, y == 0, x == WIDTH, y == WIDTH, np.hypot(x, y) < 1]
        assert [side.sum() for side in sides] == [n, n, n / 2, n / 2, n]
        # With all corners on the circle, the polygon consists of triangles with this area.
        assert WIDTH**2 - mesh.areas.sum() == pytest.approx(n / 2 * np.sin(np.pi / 2 / n))
        n *= 2


@pytest.mark.parametrize("k", [1, 2])
def test_adapted_meshes(k):
    """Every edge of the hole is a chord of the circle, and nothing else reaches into it."""
    for space, _ in adapted(k, 1000):
        mesh = space.mesh
        edges = mesh.edges[mesh.boundary_edges]
        x, y = mesh.points[edges].mean(axis=1).T
        at_hole = np.hypot(x, y) < 1
        assert np.all(at_hole | (x == 0) | (y == 0) | (x == WIDTH) | (y == WIDTH))
        ends = mesh.points[edges[at_hole]]
        assert np.allclose(np.hypot(*np.moveaxis(ends, 2, 0)), 1, rtol=0, atol=1e-15)
        assert np.hypot(*mesh.points.T).min() > 1 - 1e-15
        angles = np.diff(np.sort(np.arctan2(*ends[:, :, ::-1].transpose(2, 0, 1)), axis=1))
        assert angles.sum() == pytest.approx(np.pi / 2)
        assert WIDTH**2 - mesh.areas.sum() == pytest.approx(np.sin(angles).sum() / 2)


def test_stress_at_a_vertex():
    """P2 contains this displacement, so its stress is the same in all triangles at a point."""
    space, (lam, mu) = Space(quarter_plate(4), 2), MATERIAL
    x, y = space.nodes.T
    u = np.column_stack([x**2 + x * y, y**2])
    for x, y in space.mesh.points[::3]:
        dilation = lam * (2 * x + y + 2 * y)
        expected = [[dilation + 2 * mu * (2 * x + y), mu * x], [mu * x, dilation + 4 * mu * y]]
        assert np.allclose(stress_at(space, u, (x, y)), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("k", [1, 2])
def test_order_on_the_circle(results, k):
    measured = orders(results["circle"][f"P{k}"], "relative_energy_error")
    assert measured[-1] == pytest.approx(k, abs=0.04)


def index(rows):
    return np.array([row["relative_estimate"] / row["relative_energy_error"] for row in rows])


@pytest.mark.parametrize("element", ["P1", "P2"])
def test_effectivity_index_on_the_circle(results, element):
    measured = index(results["circle"][element])
    # It still rises slowly, but less and less.
    assert np.all(np.diff(measured) > 0) and measured[-1] < 1.03 * measured[-2]


@pytest.mark.parametrize("k", [1, 2])
def test_adaptive_refinement(results, k):
    """The rate is the same as that of uniform refinement, and the energy error is smaller."""
    uniform, adaptive = (results[name][f"P{k}"] for name in ("circle", "adaptive"))
    assert rate(adaptive, "relative_energy_error") == pytest.approx(k / 2, abs=0.02)
    error_times_rate = [
        rows[-1]["relative_energy_error"] * rows[-1]["unknowns"] ** (k / 2)
        for rows in (uniform, adaptive)
    ]
    assert error_times_rate[1] < 0.85 * error_times_rate[0]
    measured = index(adaptive)
    assert max(measured) < 1.2 * min(measured)


def test_estimator_does_not_see_the_polygon(results):
    """The estimate falls further while the true error stays the same."""
    rows = results["polygon"]["P2"]
    estimates = np.array([row["relative_estimate"] for row in rows])
    assert np.all(estimates[1:] < 0.6 * estimates[:-1])
    assert index(rows)[-1] < 0.3 * index(rows)[0]


def test_stress_concentration(results):
    last = {element: rows[-1] for element, rows in results["circle"].items()}
    for element, tolerance in {"P1": 0.05, "P2": 0.001}.items():
        assert last[element]["stress_at_top"] == pytest.approx(3, abs=tolerance)
        assert last[element]["stress_at_side"] == pytest.approx(-1, abs=tolerance)


def test_stress_grows_at_the_corners_of_a_fixed_polygon(results):
    rows = results["polygon"]["P2"]
    errors = [row["relative_energy_error"] for row in rows]
    assert min(errors[2:]) > 0.99 * errors[1]
    # The angle of the plate at a corner of the polygon. As at the corner of the L-shaped domain,
    # the stress is r^(a - 1) with the smallest positive solution a of a sin(w) + sin(a w) = 0.
    w = np.pi + np.pi / 2 / 8
    a = brentq(lambda a: a * np.sin(w) + np.sin(a * w), 0.5, 0.99)
    top = np.array([row["stress_at_top"] for row in rows])
    assert top[2:] / top[1:-1] == pytest.approx(2 ** (1 - a), rel=0.005)


def test_stored_results_are_reproduced(results):
    stored = records.read("plate_with_hole")["data"]
    for case, elements in results.items():
        for element, rows in elements.items():
            for new, old in zip(rows, stored[case][element], strict=True):
                assert new == pytest.approx(old, rel=1e-6)


def test_stored_meshes_are_reproduced():
    stored = records.read("hole_meshes")["data"]
    for element, mesh in meshes().items():
        for name, numbers in mesh.items():
            assert np.allclose(numbers, stored[element][name], rtol=0, atol=1e-12)
