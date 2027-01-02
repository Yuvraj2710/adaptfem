"""Errors of P1 and P2 for a smooth displacement and temperature that change over time.

Two solutions show the error in space and the error in time on their own. The first one is that of
thermoelastic_convergence.py and grows linearly in time. The backward Euler method reproduces this,
so its error comes from the mesh. The second one is quadratic in space and decays. P2 reproduces
the quadratic functions, so its error comes from the steps.
"""

import elasticity_convergence as elastic
import numpy as np
import poisson_convergence as steady
import records
from space_time import errors

from adaptfem.errors import energy_error, h1_seminorm_error, l2_error
from adaptfem.lagrange import Space
from adaptfem.mesh import unit_square
from adaptfem.transient import at, plane_strain, plane_stress, solve

# Young's modulus, Poisson's ratio, expansion, capacity, conductivity and reference temperature.
DATA = 1, 0.3, 1, 1, 1, 0.1
CASES = {"plane strain": plane_strain(*DATA), "plane stress": plane_stress(*DATA)}
TIMES = [0, 0.1, 0.4, 1]
STEPS = [4, 8, 16, 32, 64]


def growing(material, heat):
    """The loads, the heat sources and the exact fields of the first solution."""
    displacement = elastic.displacement
    shape = (
        displacement,
        lambda x, y: (np.pi + 1) * displacement(x, y)[1],
        *elastic.exact_solution(material[:2]),
        steady.solution,
        steady.gradient,
        lambda x, y: -steady.source(x, y),
    )
    return over_time(material, heat, shape, lambda t: 1 + t, lambda t: 1)


def decaying(material, heat):
    """The same for the second solution."""
    lam, mu, _ = material
    shape = (
        lambda x, y: (x**2, x * y),
        lambda x, y: 3 * x,
        lambda x, y: ((3 * lam + 4 * mu) * x, (3 * lam + 2 * mu) * x, mu * y),
        lambda x, y: (-3 * lam - 5 * mu + 0 * x, 0 * x),
        lambda x, y: x**2 + x * y,
        lambda x, y: (2 * x + y, x),
        lambda x, y: 2 + 0 * x,
    )
    return over_time(material, heat, shape, lambda t: np.exp(-t), lambda t: -np.exp(-t))


def over_time(material, heat, shape, growth, rate):
    """Fields that keep their shape and are multiplied by growth(t), whose derivative is rate(t).

    The functions in shape are the displacement, its divergence, the elastic stress with the force
    that belongs to it, and the temperature with its gradient and its Laplacian. The traction is
    given on the side y = 1 and the flux on the side x = 1.
    """
    (_, _, beta), (capacity, conductivity, reference) = material, heat
    displacement, divergence, stress, elastic_force, temperature, gradient, laplacian = shape

    def force(x, y):
        return np.add(elastic_force(x, y), np.multiply(beta, gradient(x, y)))

    def traction(x, y):
        _, yy, xy = stress(x, y)
        return xy, yy - beta * temperature(x, y)

    def flux(x, y):
        return conductivity * gradient(x, y)[0]

    def source(x, y, t):
        content = capacity * temperature(x, y) + reference * beta * divergence(x, y)
        return rate(t) * content - growth(t) * conductivity * laplacian(x, y)

    def grown(*functions):
        return [lambda x, y, t, f=f: np.multiply(growth(t), f(x, y)) for f in functions]

    loading = grown(force, displacement, traction)
    return loading, [source, *grown(temperature, flux)], grown(stress, temperature, gradient)


def computed(space, case, times, loading, heating):
    """What transient.solve returns, starting from the exact nodal values."""
    top = space.mesh.boundary_edges_where(lambda x, y: y == 1)
    right = space.mesh.boundary_edges_where(lambda x, y: x == 1)
    displacement, temperature = at(times[0], (loading[1], heating[1]))
    before = np.column_stack(displacement(*space.nodes.T)), temperature(*space.nodes.T)
    return solve(space, *case, times, (*loading, (top, top)), (*heating, right), before)


def measure(mesh, degree, case):
    """The errors of the first solution at the last time."""
    space = Space(mesh, degree)
    loading, heating, exact = growing(*case)
    u, temperature = (field[-1] for field in computed(space, case, TIMES, loading, heating))
    _, displacement, _ = at(TIMES[-1], loading)
    stress, exact_temperature, gradient = at(TIMES[-1], exact)
    parts = [l2_error(space, u[:, c], lambda x, y, c=c: displacement(x, y)[c]) for c in (0, 1)]
    return {
        "h": mesh.edge_lengths.max(),
        "nodes": len(space.nodes),
        "displacement_l2_error": np.hypot(*parts),
        "displacement_energy_error": energy_error(space, u, case[0][:2], stress),
        "temperature_l2_error": l2_error(space, temperature, exact_temperature),
        "temperature_h1_error": h1_seminorm_error(space, temperature, gradient),
    }


def measure_steps(steps, case):
    """The errors of the second solution over the whole time."""
    space = Space(unit_square(4, steady.JITTER["perturbed"], steady.SEED), 2)
    times = np.linspace(0, 1, steps + 1)
    loading, heating, exact = decaying(*case)
    fields = computed(space, case, times, loading, heating)
    return {"steps": steps, "step": 1 / steps, **errors(space, *case, times, fields, exact)}


def study():
    in_time = {name: [measure_steps(n, case) for n in STEPS] for name, case in CASES.items()}
    return {"space": elastic.study(CASES, measure, refinements=3), "time": in_time}


if __name__ == "__main__":
    records.write("transient_convergence", steady.SEED, study())
