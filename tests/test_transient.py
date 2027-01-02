import numpy as np
import pytest

from adaptfem import elasticity, poisson, thermoelasticity, transient
from adaptfem.assembly import factorize, mass, stiffness
from adaptfem.estimator import estimate_transient
from adaptfem.lagrange import Space
from adaptfem.mesh import Mesh, unit_square
from adaptfem.transient import plane_strain, plane_stress, solve

YOUNG, POISSON, EXPANSION = 200.0, 0.3, 0.1
CAPACITY, CONDUCTIVITY, REFERENCE = 30.0, 20.0, 4.0
DATA = YOUNG, POISSON, EXPANSION, CAPACITY, CONDUCTIVITY, REFERENCE
CASES = {"strain": plane_strain(*DATA), "stress": plane_stress(*DATA)}
MESH = unit_square(3, jitter=0.25, seed=1)
NOT_LEFT = MESH.boundary_edges_where(lambda x, y: x > 0)
NOT_BOTTOM = MESH.boundary_edges_where(lambda x, y: y > 0)


def zero(x, y, t):
    return 0 * x


def no_vector(x, y, t):
    return 0, 0


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("degree", [1, 2])
def test_patch(degree, case):
    """A solution that is linear in time is reproduced if the space contains it at every time.

    On the left side the temperature and the displacement along x are given, and at the bottom the
    displacement along y. Elsewhere the flux and the traction are given.
    """
    q, (material, heat) = degree - 1, CASES[case]  # q switches the quadratic terms on
    (lam, mu, beta), (capacity, conductivity, reference) = material, heat

    def temperature(x, y, t):
        return (1 + t) * (3 + x - 2 * y + q * (x**2 - 3 * x * y))

    def displacement(x, y, t):
        return (2 - t) * (2 * x + y + q * (x**2 + y**2)), (2 - t) * (x + 3 * y + q * x * y)

    def slopes(x, y, t):
        return (1 + t) * (1 + q * (2 * x - 3 * y)), (1 + t) * (-2 - 3 * q * x)

    def source(x, y, t):
        # The divergence of the displacement is (2 - t) (5 + 3 q x).
        content = capacity * temperature(x, y, 0) - reference * beta * (5 + 3 * q * x)
        return content - conductivity * 2 * q * (1 + t)

    def force(x, y, t):
        slope_x, slope_y = slopes(x, y, t)
        return beta * slope_x - (2 - t) * q * (3 * lam + 7 * mu), beta * slope_y

    def along_normal(x, y, field_x, field_y):
        return (1.0 * (x == 1) - (x == 0)) * field_x + (1.0 * (y == 1) - (y == 0)) * field_y

    def flux(x, y, t):
        return conductivity * along_normal(x, y, *slopes(x, y, t))

    def traction(x, y, t):
        normal = (2 - t) * lam * (5 + 3 * q * x) - beta * temperature(x, y, t)
        xx, yy = (normal + (2 - t) * 2 * mu * e for e in (2 + 2 * q * x, 3 + q * x))
        xy = (2 - t) * mu * (2 + 3 * q * y)
        return along_normal(x, y, xx, xy), along_normal(x, y, xy, yy)

    space, times = Space(MESH, degree), [0.5, 0.6, 1, 1.41, 3]
    displacements = [np.column_stack(displacement(*space.nodes.T, t)) for t in times]
    temperatures = [temperature(*space.nodes.T, t) for t in times]
    loading = force, displacement, traction, (NOT_LEFT, NOT_BOTTOM)
    heating = source, temperature, flux, NOT_LEFT
    before = displacements[0], temperatures[0]
    computed = solve(space, material, heat, times, loading, heating, before)
    assert np.allclose(computed[0], displacements, rtol=0, atol=1e-11)
    assert np.allclose(computed[1], temperatures, rtol=0, atol=1e-11)

    estimated = estimate_transient(
        space, *computed, material, heat, times, loading, heating, before
    )
    assert np.sqrt(sum(part.sum() for part in estimated)) < 1e-9


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("degree", [1, 2])
def test_sudden_load_changes_the_temperature(degree, case):
    """Hooke's law and the balance of heat in three dimensions give the response to a pull along x.

    No heat flows in this instant, although the temperature of the boundary is given.
    """
    pull, unknown = 7.0, case == "strain"
    # With the traces of strain and stress, the heat content C T + T0 beta tr(strain) becomes
    # (C + 3 T0 alpha beta) T + T0 alpha tr(stress). It stays zero. In plane strain, the stress
    # normal to the plane is a second unknown, and the strain in this direction is zero.
    at_constant_stress = CAPACITY + 3 * REFERENCE * YOUNG * EXPANSION**2 / (1 - 2 * POISSON)
    laws = [(at_constant_stress, REFERENCE * EXPANSION), (YOUNG * EXPANSION * unknown, 1)]
    right = -REFERENCE * EXPANSION * pull, POISSON * pull * unknown
    temperature, normal = np.linalg.solve(laws, right)
    strain_x = (pull - POISSON * normal) / YOUNG + EXPANSION * temperature
    strain_y = -POISSON * (pull + normal) / YOUNG + EXPANSION * temperature

    space = Space(MESH, degree)
    loading = (
        no_vector,
        no_vector,
        lambda x, y, t: (pull * (x == 1), 0),
        (NOT_LEFT, NOT_BOTTOM),
    )
    u, temperatures = solve(space, *CASES[case], [0], loading, (zero, lambda x, y, t: 99 + 0 * x))
    assert np.allclose(temperatures, temperature, rtol=1e-12, atol=0)
    assert np.allclose(u[0], space.nodes * (strain_x, strain_y), rtol=0, atol=1e-13)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("degree", [1, 2])
def test_energy_is_lost_by_conduction_and_by_the_steps(degree, case):
    """Without loads the energy cannot grow, however long a step is.

    The coupling moves energy from one field to the other and cancels in the sum.
    """
    material, heat = CASES[case]
    capacity, conductivity, reference = heat
    space = Space(MESH, degree)
    elastic = elasticity.stiffness(space, material[:2])

    def energy(u, temperature):
        stored = capacity / reference * temperature @ (mass(space) @ temperature)
        return (u.ravel() @ (elastic @ u.ravel()) + stored) / 2

    held = MESH.boundary_edges_except(NOT_LEFT)
    before = np.random.default_rng(0).uniform(-1, 1, (3, len(space.nodes)))
    before[:, np.unique(space.edge_nodes[held])] = 0
    before, times = (before[:2].T, before[2]), [0, 1e-3, 0.1, 50]
    loading = no_vector, no_vector, no_vector, (NOT_LEFT, NOT_LEFT)
    heating = zero, zero, zero, NOT_LEFT
    u, temperatures = solve(space, *CASES[case], times, loading, heating, before)
    start = energy(*before)
    for step, *state in zip(np.diff(times, prepend=0), u, temperatures, strict=True):
        changes = (new - old for new, old in zip(state, before, strict=True))
        flow = step * conductivity / reference * state[1] @ (stiffness(space) @ state[1])
        balance = energy(*state) - energy(*before) + energy(*changes) + flow
        assert balance == pytest.approx(0, abs=1e-12 * start)
        before = state


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("degree", [1, 2])
def test_constant_loads_lead_to_the_steady_state(degree, case):
    """After a very long step, both fields solve the problem with a one-way coupling."""
    material, heat = CASES[case]
    conductivity, space = heat[1], Space(MESH, degree)
    loads = [lambda x, y: (x * y, 30 - x), lambda x, y: (0, x * y), lambda x, y: (y, 9 * x)]
    sources = [lambda x, y: 40 * np.exp(x), lambda x, y: np.sin(5 * y), lambda x, y: 60 * x * y]

    def over_time(functions):
        return [lambda x, y, t, f=f: f(x, y) for f in functions]

    loading = *over_time(loads), (NOT_LEFT, NOT_BOTTOM)
    heating = *over_time(sources), NOT_LEFT
    u, temperatures = solve(space, material, heat, [0, 1e12], loading, heating)

    source, wall, flux = sources
    temperature = poisson.solve(
        space,
        lambda x, y: source(x, y) / conductivity,
        wall,
        lambda x, y: flux(x, y) / conductivity,
        NOT_LEFT,
    )
    assert np.allclose(temperatures[-1], temperature, rtol=0, atol=1e-9)
    steady = thermoelasticity.solve(space, material, temperature, *loads, (NOT_LEFT, NOT_BOTTOM))
    assert np.allclose(u[-1], steady, rtol=0, atol=1e-9)


@pytest.mark.parametrize("degree", [1, 2])
def test_results_do_not_change_with_the_units(degree):
    """In SI units the entries of the matrix differ by many orders of magnitude."""

    def run(length, stress, degrees, time):
        # In the second run, these become numbers of the size that they have for steel.
        heat = 1.5 * stress / degrees, 1.5 * stress / degrees * length**2 / time, 4e-3 * degrees

        def traction(x, y, t):
            return 0, -1e-3 * stress * (y > 0.99 * length) * (1 + x / length)

        def wall(x, y, t):
            return 2e-4 * degrees + 0 * x

        space = Space(Mesh(length * MESH.points, MESH.triangles), degree)
        material, heat = plane_strain(stress, 0.3, 1 / degrees, *heat)
        loading = no_vector, no_vector, traction, (NOT_LEFT, NOT_BOTTOM)
        times, heating = time * np.array([0, 1e-3, 0.1]), (zero, wall, zero, NOT_LEFT)
        u, temperatures = solve(space, material, heat, times, loading, heating)
        return u / length, temperatures / degrees

    for first, second in zip(run(1, 1, 1, 1), run(0.01, 2e11, 8e4, 7), strict=True):
        assert np.allclose(first, second, rtol=0, atol=1e-12 * abs(first).max())


def test_equal_steps_share_one_factorization(monkeypatch):
    """The steps of linspace are not exactly equal, because the times are rounded."""
    matrices = []

    def counted(matrix, fixed):
        matrices.append(matrix)
        return factorize(matrix, fixed)

    monkeypatch.setattr(transient, "factorize", counted)
    times = np.linspace(0, 1, 11)
    assert len(np.unique(np.diff(times))) > 1
    solve(Space(MESH, 1), *CASES["strain"], times, (no_vector, no_vector), (zero, zero))
    assert len(matrices) == 2  # one for the first state and one for all steps


def test_times_that_do_not_increase_are_rejected():
    with pytest.raises(ValueError, match="have to increase"):
        solve(Space(MESH, 1), *CASES["strain"], [0, 1, 1], (no_vector, no_vector), (zero, zero))
