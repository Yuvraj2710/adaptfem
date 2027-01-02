"""A block that is squeezed suddenly between two rigid plates, against the exact solution.

This is Mandel's problem of poroelasticity with the temperature in place of the pore pressure. The
block -1 < x < 1, -1 < y < 1 is in plane strain. Both plates press on it with a force of 2, which
acts from the start and then stays constant. They are smooth and let no heat through. The sides
x = -1 and x = 1 are free of traction and have the temperature 0.

The temperature and the displacement are series from section 6.2 of F. Bertrand et al.,
arXiv:2603.18241. As there, the quarter with x > 0 and y > 0 is computed, and the exact displacement
of the plate is given in place of its force.
"""

from functools import cache

import numpy as np
import records

from adaptfem.assembly import divergence
from adaptfem.elasticity import stiffness
from adaptfem.lagrange import Space
from adaptfem.mesh import unit_square
from adaptfem.transient import plane_strain, solve

# The values of reference * beta^2 / (capacity * (lam + 2 mu)).
COUPLINGS = 0.05, 0.5, 5
# The squares along each side of the quarter and the number of steps.
RUNS = {1: [(8, 20), (16, 80), (32, 320)], 2: [(4, 20), (8, 80), (16, 320)]}
# The last time and those of the profiles, multiplied by the diffusivity.
END, MOMENTS = 0.4, (0.01, 0.05, 0.2, 0.4)


def body(coupling):
    (lam, mu, beta), _ = plane_strain(1, 0.3, 1, 1, 1, 0)
    return plane_strain(1, 0.3, 1, 1, 1, coupling * (lam + 2 * mu) / beta**2)


def exact_solution(material, heat, terms=200):
    """The diffusivity, the temperature at the start, and three functions of a place and a time.

    The functions are the temperature and the displacement along x, which only depend on x, and the
    displacement along y, which only depends on y.
    """
    (lam, mu, beta), (capacity, conductivity, reference) = material, heat
    # As long as no heat flows, the body behaves like an elastic one with a larger lam.
    stiffer = lam + reference * beta**2 / capacity
    later, first = lam / (2 * (lam + mu)), stiffer / (2 * (stiffer + mu))
    diffusivity = conductivity / (capacity + reference * beta**2 / (lam + 2 * mu))
    start = reference * beta / capacity * (1 - 2 * first) / (2 * mu)
    # Every interval from n pi to (n + 1/2) pi contains one root of tan(r) = factor * r.
    factor = (1 - later) / (first - later)
    below = np.pi * np.arange(terms)
    roots = below + np.pi / 2
    for _ in range(100):
        roots = below + np.arctan(factor * roots)
    sines, cosines = np.sin(roots), np.cos(roots)

    def decay(t):
        return np.exp(-(roots**2) * diffusivity * t) / (roots - sines * cosines)

    def temperature(x, t):
        shapes = np.cos(np.multiply.outer(x, roots)) - cosines
        return 2 * start * shapes @ (sines * decay(t))

    def along_x(x, t):
        uniform = later / 2 - first * (sines * cosines) @ decay(t)
        return (uniform * x + np.sin(np.multiply.outer(x, roots)) @ (cosines * decay(t))) / mu

    def along_y(y, t):
        # At the start the body is uniform, and the series converges slowly.
        if t == 0:
            return (first - 1) / (2 * mu) * y
        return ((later - 1) / 2 + (1 - first) * (sines * cosines) @ decay(t)) / mu * y

    return diffusivity, start, temperature, along_x, along_y


def no_load(x, y, t):
    return 0 * x, 0 * x


def no_heat(x, y, t):
    return 0 * x


@cache
def squeeze(n, degree, steps, coupling):
    """The force on the plate, and the computed and the exact temperatures along the line y = 0.

    The times are multiplied by the diffusivity, and the temperatures are divided by the one at the
    start.
    """
    material, heat = body(coupling)
    diffusivity, start, temperature, _, along_y = exact_solution(material, heat)
    space, times = Space(unit_square(n), degree), np.linspace(0, END, steps + 1)
    given = space.mesh.boundary_edges_where
    free = given(lambda x, y: x > 0), given(lambda x, y: (x == 0) | (x == 1))
    loading = no_load, lambda x, y, t: (0 * x, along_y(y, t)), no_load, free
    heating = no_heat, no_heat, no_heat, given(lambda x, y: x < 1)
    u, temperatures = solve(space, material, heat, times / diffusivity, loading, heating)

    lam, mu, beta = material
    forces = stiffness(space, (lam, mu)) @ u.reshape(steps + 1, -1).T
    forces -= beta * divergence(space).T @ temperatures.T
    on_plate = 2 * np.flatnonzero(space.nodes[:, 1] == 1) + 1
    line = np.flatnonzero(space.nodes[:, 1] == 0)
    line = line[np.argsort(space.nodes[line, 0])]
    x = space.nodes[line, 0]
    later = [temperature(x, t) / start for t in times[1:] / diffusivity]
    return {
        "times": times,
        "force": -forces[on_plate].sum(axis=0),
        "x": x,
        "computed": temperatures[:, line] / start,
        "exact": np.array([np.ones_like(x), *later]),
    }


def measure(n, degree, steps, coupling):
    """The errors at the center and of the force, which is 1, are the largest ones at any time."""
    found = squeeze(n, degree, steps, coupling)
    center, exact = found["computed"][:, 0], found["exact"][:, 0]
    return {
        "squares": n,
        "steps": steps,
        "step": END / steps,
        "temperature_error_at_start": abs(found["computed"][0] - 1).max(),
        "temperature_error": abs(center - exact).max(),
        "force_error": abs(found["force"] - 1).max(),
        "largest_temperature": center.max(),
        "time_of_largest": found["times"][center.argmax()],
    }


def exact_peak(coupling):
    """The largest temperature at the center at any of 4000 times."""
    diffusivity, start, temperature, *_ = exact_solution(*body(coupling))
    times = END * np.arange(1, 4001) / 4000
    center = np.array([temperature(0, t) / start for t in times / diffusivity])
    return {"largest_temperature": center.max(), "time_of_largest": times[center.argmax()]}


def study():
    """The errors of all runs, and temperatures over time and over x for a figure."""
    results = {"exact": {str(coupling): exact_peak(coupling) for coupling in COUPLINGS}}
    for k, runs in RUNS.items():
        results[f"P{k}"] = {
            str(coupling): [measure(n, k, steps, coupling) for n, steps in runs]
            for coupling in COUPLINGS
        }
    (n, steps), kinds = RUNS[2][-1], ("exact", "computed")
    history, profiles = {}, {}
    for coupling in COUPLINGS:
        found = squeeze(n, 2, steps, coupling)
        history["time"] = found["times"][::4].tolist()
        history[str(coupling)] = {kind: found[kind][::4, 0].tolist() for kind in kinds}
        if coupling == COUPLINGS[1]:
            profiles["x"] = found["x"].tolist()
            for moment in MOMENTS:
                i = round(moment / END * steps)
                profiles[str(moment)] = {kind: found[kind][i].tolist() for kind in kinds}
    return results | {"history": history, "profiles": profiles}


if __name__ == "__main__":
    records.write("sudden_load", None, study())
