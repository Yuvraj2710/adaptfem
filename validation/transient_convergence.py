"""Errors of P1 and P2 for a smooth displacement and temperature that change over time.

Two solutions show the error in space and the error in time on their own. The first one is that of
thermoelastic_convergence.py and grows linearly in time. The backward Euler method reproduces this,
so its error comes from the mesh. The second one is quadratic in space and decays. P2 reproduces
the quadratic functions, so its error comes from the steps.

Both also show how the two parts of the estimated error follow the true one.
"""

import elasticity_convergence as elastic
import numpy as np
import poisson_convergence as steady
import records
from space_time import errors

from adaptfem.assembly import stiffness
from adaptfem.errors import energy_error, h1_seminorm_error, l2_error
from adaptfem.estimator import estimate_transient
from adaptfem.lagrange import Space
from adaptfem.mesh import refine_uniformly, unit_square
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
    """What transient.solve returns if it starts from the exact nodal values, and its arguments."""
    top = space.mesh.boundary_edges_where(lambda x, y: y == 1)
    right = space.mesh.boundary_edges_where(lambda x, y: x == 1)
    displacement, temperature = at(times[0], (loading[1], heating[1]))
    before = np.column_stack(displacement(*space.nodes.T)), temperature(*space.nodes.T)
    data = times, (*loading, (top, top)), (*heating, right), before
    return solve(space, *case, *data), data


def rated(space, case, fields, data, exact):
    """The error over the whole time and its estimate."""
    parts = [part.sum() for part in estimate_transient(space, *fields, *case, *data)]
    names = "mesh_estimate", "steps_estimate", "estimate"
    estimates = dict(zip(names, np.sqrt([*parts, sum(parts)]), strict=True))
    return errors(space, *case, data[0], fields, exact) | estimates


def published_steps_estimate(space, heat, times, temperature):
    """The estimate of Ern and Meunier for the error from the steps, equation (4.10)."""
    _, conductivity, reference = heat
    changes = np.diff(temperature, axis=0).T
    squares = np.sum(changes * (stiffness(space) @ changes), axis=0)
    return np.sqrt(conductivity / reference * np.diff(times) / 3 @ squares)


def measure(mesh, degree, case):
    """The errors of the first solution at the last time, at the first one and over all of them.

    The last ones are also measured without the first step, as if the run had started later.
    """
    space = Space(mesh, degree)
    loading, heating, exact = growing(*case)
    fields, data = computed(space, case, TIMES, loading, heating)
    over_all = rated(space, case, fields, data, exact)
    shorter = data[0][1:], *data[1:3], [field[1] for field in fields]
    later = rated(space, case, [field[1:] for field in fields], shorter, exact)
    u, temperature = (field[-1] for field in fields)
    _, displacement, _ = at(TIMES[-1], loading)
    stress, exact_temperature, gradient = at(TIMES[-1], exact)
    first, (_, first_exact, first_gradient) = fields[1][0], at(TIMES[0], exact)
    parts = [l2_error(space, u[:, c], lambda x, y, c=c: displacement(x, y)[c]) for c in (0, 1)]
    return {
        "h": mesh.edge_lengths.max(),
        "nodes": len(space.nodes),
        "displacement_l2_error": np.hypot(*parts),
        "displacement_energy_error": energy_error(space, u, case[0][:2], stress),
        "temperature_l2_error": l2_error(space, temperature, exact_temperature),
        "temperature_h1_error": h1_seminorm_error(space, temperature, gradient),
        "first_temperature_l2_error": l2_error(space, first, first_exact),
        "first_temperature_h1_error": h1_seminorm_error(space, first, first_gradient),
        "error": over_all["error"],
        "estimate": over_all["estimate"],
        "later_error": later["error"],
        "later_estimate": later["estimate"],
    }


def measure_steps(steps, case, refinements=0):
    """The errors of the second solution over the whole time."""
    mesh = unit_square(4, steady.JITTER["perturbed"], steady.SEED)
    for _ in range(refinements):
        mesh = refine_uniformly(mesh)
    space, times = Space(mesh, 2), np.linspace(0, 1, steps + 1)
    *conditions, exact = decaying(*case)
    fields, data = computed(space, case, times, *conditions)
    return {
        "steps": steps,
        "step": 1 / steps,
        **rated(space, case, fields, data, exact),
        "published_steps_estimate": published_steps_estimate(space, case[1], times, fields[1]),
    }


def study():
    return {
        "space": elastic.study(CASES, measure, refinements=3),
        "time": {name: [measure_steps(n, case) for n in STEPS] for name, case in CASES.items()},
        "time_on_finer_meshes": {
            f"{4 * 2**r} by {4 * 2**r} squares": [
                measure_steps(n, CASES["plane strain"], r) for n in STEPS
            ]
            for r in (1, 2)
        },
    }


if __name__ == "__main__":
    records.write("transient_convergence", steady.SEED, study())
