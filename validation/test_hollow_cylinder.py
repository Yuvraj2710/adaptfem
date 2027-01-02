import numpy as np
import pytest
import records
from differences import force_of, slopes, stress_of
from hollow_cylinder import (
    CASES,
    SURFACES,
    exact_slopes,
    exact_temperature,
    problem,
    quarter_ring,
    study,
    traction_of,
)
from poisson_convergence import orders


@pytest.fixture(scope="module")
def results():
    return study()


def test_exact_temperature():
    random = np.random.default_rng(0)
    radius, angle = random.uniform(1, 2, 100), random.uniform(0, 2 * np.pi, 100)
    x, y = radius * np.cos(angle), radius * np.sin(angle)
    assert np.allclose(exact_slopes(x, y), slopes(exact_temperature, x, y), rtol=0, atol=1e-9)
    # Without a source the temperature is harmonic, so its mean over a circle is that at the center.
    turn = np.linspace(0, 2 * np.pi, 64, endpoint=False)[:, None]
    around = exact_temperature(x + 0.1 * np.cos(turn), y + 0.1 * np.sin(turn))
    assert np.allclose(around.mean(axis=0), exact_temperature(x, y), rtol=0, atol=1e-13)
    assert [exact_temperature(r, 0) for r in SURFACES.values()] == [1, 0]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("ratio", [0, 0.3, 0.49])
def test_exact_solution(case, ratio):
    (lam, mu, beta), displacement, stress = problem(case, ratio)
    random = np.random.default_rng(0)
    radius, angle = random.uniform(1, 2, 100), random.uniform(0, 2 * np.pi, 100)
    c, s = np.cos(angle), np.sin(angle)
    x, y = radius * c, radius * s
    xx, yy, xy = stress_of(displacement, (lam, mu), x, y)
    pressure = beta * exact_temperature(x, y)
    assert np.allclose(stress(x, y), (xx - pressure, yy - pressure, xy), rtol=0, atol=1e-7)
    assert np.allclose(force_of(stress, x, y), 0, atol=1e-7)
    for r in SURFACES.values():
        xx, yy, xy = stress(r * c, r * s)
        assert np.allclose([xx * c + xy * s, xy * c + yy * s], 0, atol=1e-14)


@pytest.mark.parametrize("case", CASES)
def test_traction_on_the_straight_edges(case):
    """The region between an edge and its arc is in balance, and there is no force on the arc."""
    n = 4
    _, _, exact_stress = problem(case)
    places, weights = np.polynomial.legendre.leggauss(12)
    directions = np.exp(1j * np.pi / 2 / n * np.arange(n + 1))
    for radius in SURFACES.values():
        start, end = radius * directions[:-1, None], radius * directions[1:, None]
        points = (start + end + places * (end - start)) / 2
        traction = np.array(traction_of(exact_stress, n)(points.real, points.imag))
        assert np.allclose(traction @ weights, 0, atol=1e-12)
        assert abs(traction).max() > 0.05


def test_mesh():
    for n in (4, 10):
        mesh = quarter_ring(n)
        edges = mesh.points[mesh.edges[mesh.boundary_edges]]
        x, y = edges.mean(axis=1).T
        on_circles = [np.all(np.isclose(np.hypot(*edges.T), r), axis=0) for r in (1, 2)]
        assert [np.sum(side) for side in (x == 0, y == 0, *on_circles)] == [n / 2, n / 2, n, n]
        # Each of the two polygons consists of triangles that meet at the center.
        assert mesh.areas.sum() == pytest.approx((4 - 1) * n / 2 * np.sin(np.pi / 2 / n))


ERRORS = [
    f"relative_{name}_error"
    for name in ("temperature_l2", "temperature_h1", "displacement_l2", "energy")
]


def last_orders(rows):
    return [orders(rows, error)[-1] for error in ERRORS]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize(("element", "expected"), [("P1", (2, 1, 2, 1)), ("P2", (2, 1.5, 2, 2))])
def test_orders(results, case, element, expected):
    """The edges are straight, which costs P2 a part of its orders, but not that of the stress."""
    assert last_orders(results["cases"][case][element]) == pytest.approx(expected, abs=0.02)


@pytest.mark.parametrize(
    ("given", "expected"),
    [("exact temperature", (3, 2, 2, 2)), ("exact temperature and traction", (3, 2, 3, 2))],
)
def test_exact_values_at_the_surfaces_bring_the_orders_back(results, given, expected):
    assert last_orders(results["surfaces"][given]) == pytest.approx(expected, abs=0.02)


def index(rows):
    return np.array([row["relative_estimate"] / row["relative_energy_error"] for row in rows])


@pytest.mark.parametrize("case", CASES)
def test_estimate_of_p2_grows_relative_to_the_error(results, case):
    """The error falls with order 2, but the gradient of the temperature only with order 1.5."""
    runs = results["cases"][case]
    ratios = index(runs["P2"])
    assert np.log2(ratios[-1] / ratios[-2]) == pytest.approx(0.5, abs=0.03)
    assert index(runs["P1"]) == pytest.approx(index(runs["P1"])[-1], rel=0.12)


def test_estimate_with_exact_values_at_the_surfaces(results):
    for rows in results["surfaces"].values():
        assert index(rows) == pytest.approx(index(rows)[-1], rel=0.1)


def errors_of_the_hoop_stress(results, case, element):
    exact = results["cases"][case]["exact"]
    rows = results["cases"][case][element]
    return np.array([[abs(row[name] - value) for name, value in exact.items()] for row in rows])


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize(("k", "tolerance"), [(1, 0.03), (2, 3e-4)])
def test_hoop_stress(results, case, k, tolerance):
    errors = errors_of_the_hoop_stress(results, case, f"P{k}")
    assert errors[-1].max() < tolerance
    assert np.log2(errors[-2] / errors[-1]) == pytest.approx(k, abs=0.1)


def test_stored_results_are_reproduced(results):
    stored = records.read("hollow_cylinder")
    assert stored["seed"] is None
    for case, runs in results["cases"].items():
        for name, rows in runs.items():
            old = stored["data"]["cases"][case][name]
            if name == "exact":
                assert rows == pytest.approx(old)
            else:
                for new, row in zip(rows, old, strict=True):
                    assert new == pytest.approx(row, rel=1e-6)
    for name, rows in results["surfaces"].items():
        for new, old in zip(rows, stored["data"]["surfaces"][name], strict=True):
            assert new == pytest.approx(old, rel=1e-6)
