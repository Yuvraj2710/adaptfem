import numpy as np
import poisson_convergence
import pytest
import records
from estimator_limits import STRETCHED, h1_error_on, measure_compressed, study

from adaptfem.errors import h1_seminorm_error
from adaptfem.lagrange import Space
from adaptfem.mesh import unit_square


@pytest.fixture(scope="module")
def results():
    return study()


def index(rows):
    return np.array([row["estimate"] / row["h1_error"] for row in rows])


def powers(values, rows, parameter):
    """The exponent p in values ~ parameter^p, between each pair of consecutive rows."""
    return np.diff(np.log(values)) / np.diff(np.log([row[parameter] for row in rows]))


@pytest.mark.parametrize(("element", "unresolved"), [("P1", 2), ("P2", 1)])
def test_only_the_boundary_term_sees_values_that_the_nodes_miss(results, element, unresolved):
    complete = results["boundary_values"][element]
    without = results["boundary_values"][f"{element} without the term"]
    for row in without[:unresolved]:
        assert row["estimate"] < 1e-10
        # The computed solution is zero, so this is the size of the exact one. By Green's formula
        # its square is the integral of 8 pi sin(8 pi x)^2 along the side y = 0, up to exp(-16 pi).
        assert row["h1_error"] == pytest.approx(np.sqrt(4 * np.pi), rel=0.01)
    assert np.all(index(complete) > 1.5)
    # It matters less and less on finer meshes, because its order is higher by one half.
    assert index(complete)[-1] == pytest.approx(index(without)[-1], rel=0.01)


def test_estimate_falls_below_the_error_on_stretched_triangles(results):
    name = "P1, $u = x^2 - y^2$"
    rows = results["stretched_triangles"][name]
    assert index(rows)[-1] < 0.5
    assert powers(index(rows), rows, "aspect_ratio")[-2:] == pytest.approx(-1 / 2, abs=0.02)
    # Refinement does not help.
    finer = measure_compressed(64, 100, *STRETCHED[name])
    assert index([finer]) == pytest.approx(index(rows)[-1], rel=0.02)


@pytest.mark.parametrize("name", ["P1, $u = y^2$", "P2, $u = y^3$"])
def test_estimate_is_far_too_large_if_only_the_thin_direction_matters(results, name):
    rows = results["stretched_triangles"][name]
    assert index(rows)[-1] > 300
    assert powers(index(rows), rows, "aspect_ratio")[-2:] == pytest.approx(1, abs=0.04)


@pytest.mark.parametrize("ratio", [1, 10, 100])
def test_p2_estimate_exceeds_the_error_of_harmonic_cubics(ratio):
    """Up to a factor they are the real parts of c (x + iy)^3 with a complex number c of size 1."""
    for c in np.exp(1j * np.linspace(0, np.pi, 12, endpoint=False)):
        row = measure_compressed(
            8,
            ratio,
            2,
            lambda x, y: 0,
            lambda x, y, c=c: np.real(c * (x + 1j * y) ** 3),
            lambda x, y, c=c: (
                np.real(3 * c * (x + 1j * y) ** 2),
                -np.imag(3 * c * (x + 1j * y) ** 2),
            ),
        )
        assert row["estimate"] > 5 * row["h1_error"]


def test_p2_indicators_fall_faster_than_the_error_far_from_the_corner(results):
    rows = results["part_of_the_domain"]["P2"]
    assert np.all(np.diff(index(rows)) < 0)
    # Uniform refinement halves h and multiplies the number of triangles by four.
    error, estimate = ([row[key] for row in rows] for key in ("h1_error", "estimate"))
    assert -2 * powers(estimate, rows, "triangles")[-1] == pytest.approx(2, abs=0.02)
    assert -2 * powers(error, rows, "triangles")[-1] < 1.45


def test_p1_indicators_follow_the_error_far_from_the_corner(results):
    rows = index(results["part_of_the_domain"]["P1"])
    assert max(rows) < 1.1 * min(rows)


@pytest.mark.parametrize("k", [1, 2])
def test_error_on_a_part(k):
    space = Space(unit_square(4, jitter=0.25), k)
    u = poisson_convergence.solution(*space.nodes.T) + space.nodes[:, 0] ** 3
    part = np.arange(len(space.mesh.triangles)) < 5
    squares = [h1_error_on(t, space, u, poisson_convergence.gradient) ** 2 for t in (part, ~part)]
    whole = h1_seminorm_error(space, u, poisson_convergence.gradient)
    assert min(squares) > 0
    assert np.sqrt(sum(squares)) == pytest.approx(whole, rel=1e-12)


def test_stored_results_are_reproduced(results):
    stored = records.read("estimator_limits")["data"]
    for case, studies in results.items():
        for name, rows in studies.items():
            for new, old in zip(rows, stored[case][name], strict=True):
                # The absolute tolerance is for the estimates that are zero up to round-off.
                assert new == pytest.approx(old, rel=1e-6, abs=1e-10)
