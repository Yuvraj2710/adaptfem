import numpy as np
import pytest
import records
from cantilever import (
    DEPTH,
    FORCE,
    INERTIA,
    MATERIAL,
    POISSON,
    YOUNG,
    beam_theory,
    bending_energy_of_p1,
    deflection,
    exact_solution,
    study,
)
from differences import force_of, stress_of
from poisson_convergence import orders

from adaptfem.elasticity import stiffness
from adaptfem.lagrange import Space
from adaptfem.mesh import Mesh, grid


@pytest.fixture(scope="module")
def results():
    return study()


def test_exact_solution():
    length = 3.0
    displacement, stress = exact_solution(length)
    x, y = np.random.default_rng(0).uniform((0, -DEPTH / 2), (length, DEPTH / 2), (50, 2)).T
    assert np.allclose(stress(x, y), stress_of(displacement, MATERIAL, x, y), rtol=0, atol=1e-7)
    assert np.allclose(force_of(stress, x, y), 0, atol=1e-7)
    # No traction on the long sides, and a shear stress at the end that adds up to the force.
    for y in (-DEPTH / 2, DEPTH / 2):
        _, normal, shear = stress(x, y)
        assert np.all(normal == 0) and shear == 0
    y, weights = np.polynomial.legendre.leggauss(2)
    normal, _, shear = stress(length, y * DEPTH / 2)
    assert np.all(normal == 0)
    assert shear @ weights * DEPTH / 2 == pytest.approx(-FORCE, rel=1e-14)


def test_exact_solution_tends_to_beam_theory():
    for length in (10, 100, 1000):
        share_of_shear = (4 + 5 * POISSON) / 8 * (DEPTH / length) ** 2
        assert deflection(length) / beam_theory(length) == pytest.approx(1 + share_of_shear)


def test_energy_of_p1_in_pure_bending():
    """The formula against the stiffness matrix."""
    length, m, n = 3.0, 4, 6
    mesh = Mesh(*grid(np.linspace(0, length, m + 1), np.linspace(-DEPTH / 2, DEPTH / 2, n + 1)))
    x, y = mesh.points.T
    u = np.column_stack([-x * y, (x**2 + POISSON * y**2) / 2]).ravel()
    energy = u @ (stiffness(Space(mesh, 1), MATERIAL) @ u)
    exact = YOUNG * INERTIA * length
    expected = bending_energy_of_p1(length / m / DEPTH, 1 / n)
    assert energy / exact == pytest.approx(expected, rel=1e-12)


def test_p1_locks_as_much_as_estimated(results):
    lengths, deflections = results["slender_beams"].values()
    name = "P1, 16 by 2 rectangles"
    computed, estimated = deflections[name], deflections[f"{name}, estimated"]
    assert lengths[-3:] == [16, 32, 64]
    assert computed[-3:] == pytest.approx(estimated[-3:], rel=0.01)
    assert computed[-1] < 0.06


def test_p2_does_not_lock(results):
    deflections = results["slender_beams"]["deflections"]["P2, 16 by 2 rectangles"]
    assert min(deflections) > 0.999 and max(deflections) < 1


@pytest.mark.parametrize("k", [1, 2])
def test_refinement(results, k):
    rows = results["refinement"][f"P{k}"]
    assert orders(rows, "relative_energy_error")[-1] == pytest.approx(k, abs=0.03)
    missing = [1 - row["deflection"] for row in rows]
    assert np.all(np.diff(missing) < 0) and 0 < missing[-1] < [0.014, 1e-7][k - 1]


def test_stored_results_are_reproduced(results):
    stored = records.read("cantilever")["data"]
    beams = results["slender_beams"]
    assert beams["lengths"] == stored["slender_beams"]["lengths"]
    for name, new in beams["deflections"].items():
        assert new == pytest.approx(stored["slender_beams"]["deflections"][name], rel=1e-6)
    for element, rows in results["refinement"].items():
        for new, old in zip(rows, stored["refinement"][element], strict=True):
            assert new == pytest.approx(old, rel=1e-6)
