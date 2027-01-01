import numpy as np
import pytest
import records
from differences import force_of, stress_of
from elastic_corner import (
    FRACTIONS,
    MATERIAL,
    RATES,
    A,
    Q,
    displacement,
    exact_stress,
    on_the_free_sides,
    refined,
    solve_and_estimate,
    study,
)
from refinement import rate, refine_everywhere

from adaptfem.adaptivity import adapt
from adaptfem.assembly import boundary_load
from adaptfem.elasticity import component, plane_strain, plane_stress, stiffness


def test_constants_are_those_of_the_source():
    assert (round(A, 9), round(Q, 9)) == (0.544483737, 0.543075579)


@pytest.mark.parametrize("material", [plane_strain(2, 0.3), plane_stress(2, 0.3)])
def test_exact_solution(material):
    random = np.random.default_rng(0)
    turn, radius = random.uniform(0.3, 1.5 * np.pi - 0.3, 100), random.uniform(0.4, 0.9, 100)
    x, y = radius * np.cos(turn), radius * np.sin(turn)
    expected = stress_of(lambda x, y: displacement(x, y, material), material, x, y)
    assert np.allclose(exact_stress(x, y), expected, rtol=0, atol=1e-8)
    assert np.allclose(force_of(exact_stress, x, y), 0, atol=1e-7)
    # The sides at the corner are free of traction.
    s = np.linspace(0.1, 1, 10)
    assert np.allclose(exact_stress(s, 0 * s)[1:], 0, atol=1e-14)
    assert np.allclose(exact_stress(0 * s, -s)[::2], 0, atol=1e-14)


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("refine", [refine_everywhere, adapt])
def test_integrated_error_against_boundary_integrals(refine, degree):
    """Integration by parts gives the same energy error without an integral near the corner.

    There is no force, and the sides at the corner are free. The product of the exact stress with
    any strain is therefore the work of the traction on the other sides.
    """

    def traction(x, y):
        xx, yy, xy = exact_stress(x, y)
        sides = [x == 1, x == -1, y == 1, y == -1]
        return np.select(sides, [xx, -xx, xy, -xy]), np.select(sides, [xy, -xy, yy, -yy])

    def work(x, y):
        return np.multiply(traction(x, y), displacement(x, y))

    for space, row in refined(refine, degree, 1000):
        u, _ = solve_and_estimate(space)
        free = space.mesh.boundary_edges_where(on_the_free_sides)
        others = space.mesh.boundary_edges_except(free)
        energy = sum(boundary_load(space, component(work, c), others).sum() for c in (0, 1))
        mixed = sum(boundary_load(space, component(traction, c), others) @ u[:, c] for c in (0, 1))
        error = energy - 2 * mixed + u.ravel() @ (stiffness(space, MATERIAL) @ u.ravel())
        # Adapted meshes keep long edges on the other sides. They limit the accuracy of this check.
        assert row["relative_energy_error"] == pytest.approx(np.sqrt(error / energy), rel=3e-5)


@pytest.fixture(scope="module")
def results():
    return study()


ERROR = "relative_energy_error"


@pytest.mark.parametrize("element", ["P1", "P2"])
def test_rate(results, element):
    """With the smallest marking fraction, the adaptive runs have the expected rates."""
    for run, refinement in (("uniform", "uniform"), (f"adaptive, {min(FRACTIONS)}", "adaptive")):
        measured = rate(results[run][element], ERROR)
        assert measured == pytest.approx(RATES[refinement][element], abs=0.01)


def test_larger_marking_fractions(results):
    """P1 keeps its rate. P2 falls below it, but comes closer on the finer meshes."""
    for fraction in FRACTIONS[1:]:
        rows = results[f"adaptive, {fraction}"]
        assert rate(rows["P1"], ERROR) == pytest.approx(1 / 2, abs=0.02)
        assert 0.9 < rate(rows["P2"], ERROR) < 0.95 < rate(rows["P2"], ERROR, 10_000) < 1


def test_effectivity_index_stays_bounded(results):
    """The index stays within a factor of 1.4, while the error falls by a factor of 6 or more."""
    for elements in results.values():
        for rows in elements.values():
            index = [row["relative_estimate"] / row[ERROR] for row in rows]
            assert max(index) < 1.4 * min(index)


def test_stored_results_are_reproduced(results):
    stored = records.read("elastic_corner")["data"]
    for refinement, elements in results.items():
        for element, rows in elements.items():
            for new, old in zip(rows, stored[refinement][element], strict=True):
                assert new == pytest.approx(old, rel=1e-6)
