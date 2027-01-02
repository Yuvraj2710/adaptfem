import numpy as np
import pytest
import records
from differences import slopes
from poisson_convergence import orders
from sudden_load import COUPLINGS, MOMENTS, RUNS, body, exact_solution, measure, squeeze, study

from adaptfem.quadrature import interval_rule


@pytest.fixture(scope="module")
def results():
    return study()


@pytest.mark.parametrize("coupling", COUPLINGS)
def test_exact_solution_satisfies_the_equations(coupling):
    (lam, mu, beta), (capacity, conductivity, reference) = material, heat = body(coupling)
    diffusivity, _, temperature, along_x, along_y = exact_solution(material, heat)
    places, weights = interval_rule(40)

    def strain(x, t):
        return slopes(lambda x, y: along_x(x, t), x, 0)[0], along_y(1, t)

    def content(x, t):
        return capacity * temperature(x, t) + reference * beta * sum(strain(x, t))

    for moment in MOMENTS:
        t, step, h = moment / diffusivity, 1e-4 / diffusivity, 1e-3
        xx, yy = strain(places, t)
        pressure = beta * temperature(places, t)
        # No traction acts on the sides, and the plate has to carry a force of 1.
        assert np.allclose(lam * (xx + yy) + 2 * mu * xx - pressure, 0, rtol=0, atol=1e-9)
        assert weights @ (lam * (xx + yy) + 2 * mu * yy - pressure) == pytest.approx(-1, abs=1e-9)
        assert abs(temperature(1, t)) < 1e-15
        change = (content(places, t + step) - content(places, t - step)) / (2 * step)
        left, middle, right = (temperature(places + shift, t) for shift in (-h, 0, h))
        conducted = conductivity * (left - 2 * middle + right) / h**2
        assert np.allclose(change, conducted, rtol=0, atol=2e-4 * abs(conducted).max())


@pytest.mark.parametrize("coupling", COUPLINGS)
def test_exact_start(coupling):
    """The body is squeezed without a flow of heat, and then nothing jumps any more."""
    (lam, mu, beta), (capacity, _, reference) = material, heat = body(coupling)
    diffusivity, start, temperature, along_x, along_y = exact_solution(material, heat, 20_000)
    yy = along_y(1, 0)
    xx = -capacity * start / (reference * beta) - yy
    assert lam * (xx + yy) + 2 * mu * xx - beta * start == pytest.approx(0, abs=1e-14)
    assert lam * (xx + yy) + 2 * mu * yy - beta * start == pytest.approx(-1, rel=1e-14)
    soon = 1e-7 / diffusivity
    assert temperature(0.5, soon) == pytest.approx(start, rel=1e-3)
    assert [along_x(1, soon), along_y(1, soon)] == pytest.approx([xx, yy], rel=1e-3)


@pytest.mark.parametrize("coupling", COUPLINGS)
def test_start_against_published_formulas(coupling):
    """E. Haghighat, D. Amini and R. Juanes, arXiv:2110.03049, appendix A.1, for b, M and K_dr."""
    (lam, mu, b), (capacity, _, reference) = material, heat = body(coupling)
    ratio, modulus, drained = 0.3, reference / capacity, lam + 2 * mu / 3
    skempton = b * modulus / (drained + b**2 * modulus)
    product = b * skempton * (1 - 2 * ratio)
    undrained = (3 * ratio + product) / (3 - product)
    _, start, *_, along_y = exact_solution(material, heat)
    assert start == pytest.approx(skempton * (1 + undrained) / 3, rel=1e-14)
    assert along_y(1, 0) == pytest.approx(-(1 - undrained) / (2 * mu), rel=1e-14)


@pytest.mark.parametrize("coupling", COUPLINGS)
@pytest.mark.parametrize("element", ["P1", "P2"])
def test_computed_solution(results, coupling, element):
    rows, exact = results[element][str(coupling)], results["exact"][str(coupling)]
    assert max(row["temperature_error_at_start"] for row in rows) < 1e-11
    assert orders(rows, "temperature_error", "step")[-1] == pytest.approx(1, abs=0.06)
    assert orders(rows, "force_error", "step")[-1] == pytest.approx(0.5, abs=0.03)
    # The center gets warmer before it gets colder.
    assert exact["largest_temperature"] > 1.003
    rise = rows[-1]["largest_temperature"] - 1
    assert rise == pytest.approx(exact["largest_temperature"] - 1, rel=0.06)
    assert rows[-1]["time_of_largest"] == pytest.approx(exact["time_of_largest"], abs=0.003)


def test_steps_cause_the_error():
    (n, steps), element = RUNS[2][1], 2
    coarse, fine = (measure(m, element, steps, COUPLINGS[1]) for m in (n, 2 * n))
    assert fine["temperature_error"] == pytest.approx(coarse["temperature_error"], rel=0.02)
    assert abs(squeeze(n, element, steps, COUPLINGS[1])["force"] - 1).argmax() == 1


def test_stored_results_are_reproduced(results):
    stored = records.read("sudden_load")["data"]
    for coupling, peak in results["exact"].items():
        assert peak == pytest.approx(stored["exact"][coupling], rel=1e-6)
    for element in ("P1", "P2"):
        for coupling, rows in results[element].items():
            for new, old in zip(rows, stored[element][coupling], strict=True):
                assert new == pytest.approx(old, rel=1e-6, abs=1e-11)
    for curves in ("history", "profiles"):
        for name, values in results[curves].items():
            old = stored[curves][name]
            pairs = [(values[k], old[k]) for k in old] if isinstance(old, dict) else [(values, old)]
            for new, expected in pairs:
                assert new == pytest.approx(expected, rel=1e-6, abs=1e-11)
