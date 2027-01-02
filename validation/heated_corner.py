"""Uniform and adaptive refinement for a heated body, whose stress and temperature are singular.

The domain, the free sides and the exact stress are those of elastic_corner.py. In addition the body
is heated. One side at the corner (0, 0) has the temperature 0, no heat flows through the other one,
and there is no heat source. The gradient of the temperature is then unbounded at the corner too.
This temperature causes no stress. It only adds the displacement of a body that expands freely.
"""

from functools import partial
from itertools import islice

import elastic_corner
import numpy as np
import records
from corner_singularity import angle
from elastic_corner import CORNER, exact_stress, on_the_free_sides
from refinement import refine_everywhere, run
from thermoelastic_convergence import combined_error

from adaptfem import poisson, thermoelasticity
from adaptfem.adaptivity import adapt
from adaptfem.errors import energy_error, h1_seminorm_error
from adaptfem.estimator import estimate, estimate_thermoelastic
from adaptfem.lagrange import Space
from adaptfem.mesh import l_shape

MATERIAL = thermoelasticity.plane_strain(1, 0.3, 1)
# The temperature grows like this power of the distance from the corner.
POWER = 1 / 3
# On uniform meshes each error has the rate that its own singularity allows.
RATES = {
    "relative_energy_error": elastic_corner.RATES,
    "relative_temperature_error": elastic_corner.RATES
    | {"uniform": {"P1": POWER / 2, "P2": POWER / 2}},
}
# The last run leaves the error of the temperature out of the estimate.
RUNS = {
    "uniform": (refine_everywhere, 1),
    "adaptive": (adapt, 1),
    "adaptive, stress only": (adapt, 0),
}
# What the squared indicators of the temperature could be multiplied by, apart from the factor with
# the material. The estimator uses the area of the domain.
FACTORS = {
    "area of the domain": lambda mesh: mesh.areas.sum(),
    "squared longest edge": lambda mesh: mesh.edge_lengths[mesh.triangle_edges].max(axis=1) ** 2,
    "zero": lambda mesh: 0,
}


def exact_temperature(x, y):
    return np.hypot(x, y) ** POWER * np.sin(POWER * angle(x, y))


def exact_slopes(x, y):
    size, turn = POWER * np.hypot(x, y) ** (POWER - 1), (POWER - 1) * angle(x, y)
    return size * np.sin(turn), size * np.cos(turn)


def expansion(x, y):
    """The displacement whose strain is the thermal strain, so that there is no stress."""
    lam, mu, beta = MATERIAL
    size = beta / (2 * lam + 2 * mu) * np.hypot(x, y) ** (POWER + 1) / (POWER + 1)
    turn = (POWER + 1) * angle(x, y)
    return size * np.sin(turn), -size * np.cos(turn)


def expansion_and_stress(x, y):
    """The displacement with the singular stress of elastic_corner.py."""
    return np.add(expansion(x, y), elastic_corner.displacement(x, y, MATERIAL[:2]))


def insulated(x, y):
    return (x == 0) & (y < 0)


def solve(space, displacement):
    """The displacement and the temperature, and a function that returns the error indicators.

    The function takes a factor for the indicators of the temperature. With 1 they are those of the
    estimator, and other factors show why it needs them as they are.
    """

    def zero(x, y):
        return 0, 0

    edges = space.mesh.boundary_edges_where(insulated)
    heating = (lambda x, y: 0), exact_temperature, (lambda x, y: 0), edges
    temperature = poisson.solve(space, *heating)
    others = estimate(space, temperature, *heating)
    free = space.mesh.boundary_edges_where(on_the_free_sides)
    data = MATERIAL, temperature, zero, displacement, zero, (free, free)
    u = thermoelasticity.solve(space, *data)

    def indicators(factor=1):
        return estimate_thermoelastic(space, u, *data, temperature_indicators=factor * others)

    return (u, temperature), indicators


def solve_and_estimate(space, factor=1):
    solution, indicators = solve(space, expansion_and_stress)
    return solution, indicators(factor)


def measure(space, solution, indicators):
    """Errors relative to the size of the exact solution, and the estimate for that of the stress.

    The unknowns are those of the displacement and of the temperature together.
    """

    def errors(u, temperature):
        stress = energy_error(space, u, MATERIAL, exact_stress, CORNER, temperature)
        return stress, h1_seminorm_error(space, temperature, exact_slopes, CORNER)

    unknowns = 3 * len(space.nodes)
    for components, condition in ((2, on_the_free_sides), (1, insulated)):
        given = space.mesh.boundary_edges_except(space.mesh.boundary_edges_where(condition))
        unknowns -= components * len(np.unique(space.edge_nodes[given]))
    stress, slopes = errors(*solution)
    size, size_of_slopes = errors(*(0 * values for values in solution))
    return {
        "triangles": len(space.mesh.triangles),
        "unknowns": unknowns,
        "relative_energy_error": stress / size,
        "relative_temperature_error": slopes / size_of_slopes,
        "relative_combined_error": combined_error(space, MATERIAL, stress, slopes) / size,
        "relative_estimate": np.sqrt(indicators.sum()) / size,
    }


def refined(name, k, most_unknowns):
    refine, factor = RUNS[name]
    rounds = refine(Space(l_shape(2), k), partial(solve_and_estimate, factor=factor))
    return run(rounds, measure, most_unknowns)


def measure_free_expansion(space, solution, indicators):
    """The error of the stress, which should be zero, and its estimate for each factor."""
    u, temperature = solution
    area = space.mesh.areas.sum()
    error = energy_error(space, u, MATERIAL, lambda x, y: (0, 0, 0), None, temperature)
    return {"triangles": len(space.mesh.triangles), "energy_error": error} | {
        name: np.sqrt(indicators(factor(space.mesh) / area).sum())
        for name, factor in FACTORS.items()
    }


def free_expansion(k):
    """Results on uniform meshes if the displacement is that of the free expansion alone."""
    rounds = refine_everywhere(Space(l_shape(2), k), partial(solve, displacement=expansion))
    return [measure_free_expansion(*solved) for solved in islice(rounds, 6)]


def study():
    results = {
        name: {f"P{k}": [row for _, row in refined(name, k, 40_000)] for k in (1, 2)}
        for name in RUNS
    }
    return results | {"free expansion": {f"P{k}": free_expansion(k) for k in (1, 2)}}


if __name__ == "__main__":
    records.write("heated_corner", None, study())
