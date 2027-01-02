"""Matrices, load vectors, error indicators and thermal stresses against scikit-fem.

Both codes always use the same mesh.
"""

import numpy as np
import pytest
import skfem
from scipy.spatial import KDTree
from skfem.helpers import ddot, div, dot, eye, grad, sym_grad
from skfem.models.elasticity import lame_parameters, linear_elasticity, linear_stress, plane_stress

from adaptfem import elasticity, poisson, thermoelasticity, transient
from adaptfem.assembly import boundary_load, load, mass, pressure_load, stiffness
from adaptfem.estimator import estimate, estimate_elastic, estimate_thermoelastic
from adaptfem.lagrange import Space
from adaptfem.mesh import bisect, unit_square

ELEMENTS = {1: skfem.ElementTriP1(), 2: skfem.ElementTriP2()}
# Discontinuous functions with the degree of the strain.
LOWER = {1: skfem.ElementTriP0(), 2: skfem.ElementDG(skfem.ElementTriP1())}


def refined_at_a_corner():
    """A mesh with small triangles at the point (0, 0), like those that the adaptive loop makes."""
    mesh = unit_square(4, jitter=0.25, seed=1)
    for _ in range(8):
        at_corner = np.all(mesh.points[mesh.triangles] == 0, axis=2).any(axis=1)
        mesh = bisect(mesh, at_corner)
    return mesh


MESHES = {"moved points": unit_square(8, jitter=0.25, seed=1), "refined": refined_at_a_corner()}


@pytest.fixture(params=[(name, degree) for name in MESHES for degree in (1, 2)], ids=str)
def spaces(request):
    """Our space, theirs, and for each of our nodes the number that scikit-fem gives it."""
    name, degree = request.param
    ours = Space(MESHES[name], degree)
    # By default it sorts the vertices, and then a reference point is not the same point in both.
    their_mesh = skfem.MeshTri(ours.mesh.points.T, ours.mesh.triangles.T, sort_t=False)
    theirs = skfem.Basis(their_mesh, ELEMENTS[degree], intorder=8)
    distance, numbers = KDTree(theirs.doflocs.T).query(ours.nodes)
    assert distance.max() < 1e-14 and len(np.unique(numbers)) == theirs.N == len(ours.nodes)
    return ours, theirs, numbers


def relative_difference(ours, theirs):
    return abs(ours - theirs).max() / abs(theirs).max()


@pytest.mark.parametrize(
    ("assemble", "integrand"),
    [(stiffness, lambda u, v, w: dot(grad(u), grad(v))), (mass, lambda u, v, w: u * v)],
    ids=["stiffness", "mass"],
)
def test_matrices_agree(spaces, assemble, integrand):
    ours, theirs, numbers = spaces
    expected = skfem.BilinearForm(integrand).assemble(theirs)[numbers][:, numbers]
    assert relative_difference(assemble(ours), expected) < 1e-12


def test_elastic_stiffness_matrices_agree(spaces):
    ours, theirs, numbers = spaces
    material = elasticity.plane_strain(200, 0.3)
    vectors = skfem.Basis(theirs.mesh, skfem.ElementVector(theirs.elem), intorder=8)
    # For each direction, this lists the unknowns in the order of the element with one component.
    order = np.column_stack(vectors.split_indices())[numbers].ravel()
    expected = linear_elasticity(*material).assemble(vectors)[order][:, order]
    assert relative_difference(elasticity.stiffness(ours, material), expected) < 1e-12


def test_loads_of_a_polynomial_source_agree(spaces):
    def source(x, y):
        return 1 + x * y**2 - 3 * x**3

    ours, theirs, numbers = spaces
    form = skfem.LinearForm(lambda v, w: source(*w.x) * v)
    assert relative_difference(load(ours, source), form.assemble(theirs)[numbers]) < 1e-12


def test_loads_of_a_polynomial_flux_agree(spaces):
    def flux(x, y):
        return 2 - x**2 * y + 3 * y**3

    ours, theirs, numbers = spaces
    edges = ours.mesh.boundary_edges_where(lambda x, y: (x == 1) | (y == 0))
    sides = theirs.mesh.facets_satisfying(lambda x: np.isclose(x[0], 1) | np.isclose(x[1], 0), True)
    form = skfem.LinearForm(lambda v, w: flux(*w.x) * v)
    expected = form.assemble(skfem.FacetBasis(theirs.mesh, theirs.elem, facets=sides, intorder=8))
    assert relative_difference(boundary_load(ours, flux, edges), expected[numbers]) < 1e-12


def test_loads_of_a_pressure_agree(spaces):
    ours, theirs, numbers = spaces
    pressure = np.random.default_rng(0).uniform(-1, 1, theirs.N)
    vectors = skfem.Basis(theirs.mesh, skfem.ElementVector(theirs.elem), intorder=8)
    form = skfem.LinearForm(lambda v, w: w["pressure"] * div(v))
    expected = form.assemble(vectors, pressure=theirs.interpolate(pressure))
    order = np.column_stack(vectors.split_indices())[numbers]
    assert relative_difference(pressure_load(ours, pressure[numbers]), expected[order]) < 1e-12


# Our material, and the parameters and dimensions of Hooke's law in scikit-fem.
LAWS = {
    "plane strain": (thermoelasticity.plane_strain, lame_parameters, 3),
    "plane stress": (thermoelasticity.plane_stress, plane_stress, 2),
}


@pytest.mark.parametrize("case", LAWS)
def test_thermal_stresses_agree(spaces, case):
    """A temperature, the displacement at this temperature, and the stress that belongs to both.

    scikit-fem solves both problems itself. Its thermal stress is that of the thermal strain in its
    own law, which has three dimensions in plane strain. Its projection gives the temperature the
    degree of the strain. The heat flux and the traction are given on the side y = 1, the
    temperature and the displacement elsewhere.
    """

    def source(x, y):
        return 1 + 30 * x * y

    def flux(x, y):
        return 4 * x - y

    def wall(x, y):
        return x**2 - 2 * y

    def force(x, y):
        return np.stack([30 * x * y, x - 20 * y])

    def traction(x, y):
        return np.stack([4 * x - y, 7 * x * y])

    def displacement(x, y):
        return np.stack([x**2 * y, x * y - y**2])

    young, ratio, expansion = 200, 0.3, 0.1
    our_law, their_law, dimensions = LAWS[case]
    ours, theirs, numbers = spaces
    top, points = side_where(theirs.mesh, 1), np.array([(0.2, 0.3), (0.6, 0.1), (0.1, 0.8)])
    others = np.setdiff1d(theirs.mesh.boundary_facets(), top)

    def solved(basis, matrix, load, along_top, values):
        """Their solution, with an integrand for the side y = 1 and nodal values for the others."""
        sides = skfem.FacetBasis(basis.mesh, basis.elem, facets=top, intorder=8)
        load = load + skfem.LinearForm(along_top).assemble(sides)
        fixed = basis.get_dofs(others).flatten()
        return skfem.solve(*skfem.condense(matrix, load, x=values, D=fixed))

    def at_points(basis, values):
        rule = points.T, np.ones(len(points))
        return skfem.Basis(basis.mesh, basis.elem, quadrature=rule).interpolate(values)

    temperature = solved(
        theirs,
        skfem.BilinearForm(lambda u, v, w: dot(grad(u), grad(v))).assemble(theirs),
        skfem.LinearForm(lambda v, w: source(*w.x) * v).assemble(theirs),
        lambda v, w: flux(*w.x) * v,
        wall(*theirs.doflocs),
    )

    lame = their_law(young, ratio)
    hooke = linear_stress(*lame)

    def load(v, w):
        # A body that is heated but cannot move has this stress with a minus sign.
        pressure = hooke(eye(expansion * w["heat"], dimensions))[:2, :2]
        return dot(force(*w.x), v) + ddot(pressure, sym_grad(v))

    vectors = skfem.Basis(theirs.mesh, skfem.ElementVector(theirs.elem), intorder=8)
    order = np.column_stack(vectors.split_indices())[numbers]
    given = np.zeros(vectors.N)
    given[order] = displacement(*ours.nodes.T).T
    u = solved(
        vectors,
        linear_elasticity(*lame).assemble(vectors),
        skfem.LinearForm(load).assemble(vectors, heat=theirs.interpolate(temperature)),
        lambda v, w: dot(traction(*w.x), v),
        given,
    )
    pieces = skfem.Basis(theirs.mesh, LOWER[ours.degree], intorder=8)
    lowered = pieces.project(theirs.interpolate(temperature))
    strain = np.array(eye(-expansion * at_points(pieces, lowered), dimensions))
    strain[:2, :2] += sym_grad(at_points(vectors, u))
    stress = np.moveaxis(hooke(strain)[:2, :2], (2, 3), (0, 1))

    edges = ours.mesh.boundary_edges_where(lambda x, y: y == 1)
    material = our_law(young, ratio, expansion)
    heat = poisson.solve(ours, source, wall, flux, edges)
    data = material, heat, force, displacement, traction, (edges, edges)
    our_u = thermoelasticity.solve(ours, *data)
    our_stress = thermoelasticity.stress(ours, our_u, material, heat, points)
    assert relative_difference(heat, temperature[numbers]) < 1e-12
    assert relative_difference(our_u, u[order]) < 1e-12
    assert relative_difference(our_stress, stress) < 1e-12


@pytest.mark.parametrize("case", LAWS)
def test_coupled_steps_agree(spaces, case):
    """Steps of different length with loads, heat sources and given values that change over time.

    scikit-fem also solves for the strain normal to the plane, which is held at zero in plane strain
    and free in plane stress. So it only needs the laws in three dimensions for the stress and for
    the heat content. The traction and the heat flux are given on the side y = 1, the displacement
    and the temperature elsewhere.
    """

    def force(x, y, t):
        return np.stack([30 * x * y * t, x - 20 * y * (1 + t)])

    def traction(x, y, t):
        return np.stack([4 * x - y * t, 7 * x * y])

    def displacement(x, y, t):
        return np.stack([x**2 * y * t, x * y - y**2])

    def source(x, y, t):
        return 1 + 30 * x * y * t

    def flux(x, y, t):
        return 4 * x * t - y

    def wall(x, y, t):
        return x**2 - 2 * y * t

    young, ratio, expansion, capacity, conductivity, reference = 200, 0.3, 0.1, 3, 2, 5
    times = [0.5, 0.6, 0.9, 1.9]
    ours, theirs, numbers = spaces
    mesh, options = theirs.mesh, {"intorder": 8}
    element = skfem.ElementVector(theirs.elem) * theirs.elem * skfem.ElementDG(theirs.elem)
    mixed = skfem.Basis(mesh, element, **options)
    top = side_where(mesh, 1)
    sides = skfem.FacetBasis(mesh, element, facets=top, **options)
    walls = theirs.get_dofs(np.setdiff1d(mesh.boundary_facets(), top)).flatten()
    directions, temperatures, normals = mixed.split_indices()
    directions = directions.reshape(-1, 2)
    hooke = linear_stress(*lame_parameters(young, ratio))

    def strain(u, normal):
        whole = np.zeros((3, 3, *normal.shape))
        whole[:2, :2], whole[2, 2] = sym_grad(u), normal
        return whole

    def balance(u, heat, normal, v, q, other, w):
        return ddot(hooke(strain(u, normal) - eye(expansion * heat, 3)), strain(v, other))

    def content(u, heat, normal, v, q, other, w):
        pressure = hooke(eye(expansion * np.ones_like(heat), 3))
        return (capacity * heat + reference * ddot(pressure, strain(u, normal))) * q

    def conduction(u, heat, normal, v, q, other, w):
        return conductivity * dot(grad(heat), grad(q))

    balance, content, conduction = (
        skfem.BilinearForm(form).assemble(mixed) for form in (balance, content, conduction)
    )

    def integrals(inside, on_top):
        forms = (mixed, inside), (sides, on_top)
        return sum(skfem.LinearForm(form).assemble(basis) for basis, form in forms)

    def right_side(state, t, step):
        loads = integrals(
            lambda v, q, other, w: dot(force(*w.x, t), v),
            lambda v, q, other, w: dot(traction(*w.x, t), v),
        )
        heats = integrals(
            lambda v, q, other, w: source(*w.x, t) * q, lambda v, q, other, w: flux(*w.x, t) * q
        )
        return loads + content @ state + step * heats

    edges = ours.mesh.boundary_edges_where(lambda x, y: y == 1)
    data = young, ratio, expansion, capacity, conductivity, reference
    our_law = {"plane strain": transient.plane_strain, "plane stress": transient.plane_stress}[case]
    loading = force, displacement, traction, (edges, edges)
    u, temperature = transient.solve(
        ours, *our_law(*data), times, loading, (source, wall, flux, edges)
    )
    state = mixed.zeros()
    for i, (t, step) in enumerate(zip(times, np.diff(times, prepend=times[0]), strict=True)):
        given = mixed.zeros()
        given[directions] = displacement(*theirs.doflocs, t).T
        given[temperatures] = wall(*theirs.doflocs, t)
        # The first state follows the sudden loads, in a step of length zero with free temperatures.
        fixed = [directions[walls].ravel(), temperatures[walls] if i > 0 else []]
        fixed.append(normals if case == "plane strain" else [])
        matrix = balance + content + step * conduction
        system = matrix, right_side(state, t, step)
        fixed = np.concatenate(fixed).astype(int)
        state = skfem.solve(*skfem.condense(*system, x=given, D=fixed))
        assert relative_difference(u[i], state[directions][numbers]) < 1e-12
        assert relative_difference(temperature[i], state[temperatures][numbers]) < 1e-12


def their_terms(theirs, u, field, source, flux, gap, flux_sides):
    """Both parts of the error indicators for the equation -div(field) = source.

    The field is linear on every triangle, and is given at the quadrature points of theirs. u lists
    the nodal values of the unknown functions, and gap(slopes, x, y) computes the error of the
    gradient that belongs to the boundary values from the list of their gradients. It is the second
    part, and counts along all sides except flux_sides, which have a given flux.
    """
    mesh, options = theirs.mesh, {"intorder": 8}
    lengths = np.linalg.norm(mesh.p[:, mesh.facets[0]] - mesh.p[:, mesh.facets[1]], axis=0)

    # As a discontinuous linear function, the field has a divergence and a value on either side of
    # an edge.
    linear = skfem.ElementVector(skfem.ElementDG(skfem.ElementTriP1()))
    fields = skfem.Basis(mesh, linear, **options)
    field = fields.project(field)
    residual = skfem.Functional(lambda w: (source(*w.x) + div(w["field"])) ** 2)
    squares = residual.elemental(fields, field=fields.interpolate(field))
    inside = lengths[mesh.t2f].max(axis=0) ** 2 * squares

    squares = np.zeros(len(lengths))
    first, second = (
        skfem.InteriorFacetBasis(mesh, linear, side=side, **options) for side in (0, 1)
    )
    jump = np.subtract(first.interpolate(field), second.interpolate(field))
    form = skfem.Functional(lambda w: dot(w["jump"], w.n) ** 2)
    squares[first.find] = form.elemental(first, jump=jump) / 2

    sides = skfem.FacetBasis(mesh, linear, facets=flux_sides, **options)
    form = skfem.Functional(lambda w: (flux(*w.x) - dot(w["field"], w.n)) ** 2)
    squares[flux_sides] = form.elemental(sides, field=sides.interpolate(field))
    residuals = inside + (lengths * squares)[mesh.t2f].sum(axis=0)

    squares = np.zeros(len(lengths))
    others = np.setdiff1d(mesh.boundary_facets(), flux_sides)
    sides = skfem.FacetBasis(mesh, theirs.elem, facets=others, **options)
    # On the boundary the normal turned by a right angle is the direction of the edge.
    form = skfem.Functional(lambda w: (w["gap"][0] * w.n[1] - w["gap"][1] * w.n[0]) ** 2)
    slopes = [grad(sides.interpolate(values)) for values in u]
    gaps = gap(slopes, *sides.global_coordinates())
    squares[others] = form.elemental(sides, gap=gaps)
    return residuals, (lengths * squares)[mesh.t2f].sum(axis=0)


def side_where(mesh, axis):
    """The facets on the side x = 1 or y = 1."""
    return mesh.facets_satisfying(lambda x: np.isclose(x[axis], 1), boundaries_only=True)


def test_error_indicators_agree(spaces):
    def source(x, y):
        return 1 + 30 * x * y

    def flux(x, y):
        return 4 * x - y

    def gap(slopes, x, y):
        return np.stack([3 * x**2 * y, x**3]) - slopes[0]

    ours, theirs, numbers = spaces
    u = np.random.default_rng(0).uniform(-1, 1, theirs.N)
    field = grad(theirs.interpolate(u))
    residuals, gaps = their_terms(theirs, [u], field, source, flux, gap, side_where(theirs.mesh, 1))
    top = ours.mesh.boundary_edges_where(lambda x, y: y == 1)
    indicators = estimate(ours, u[numbers], source, lambda x, y: x**3 * y, flux, top)
    assert indicators == pytest.approx(residuals + gaps, rel=1e-12)


@pytest.mark.parametrize("heated", [False, True])
def test_elastic_error_indicators_agree(spaces, heated):
    """The traction along x is given on the side y = 1, and the one along y on the side x = 1."""
    lam, mu, beta = thermoelasticity.plane_strain(200, 0.3, 0.1)

    def force(x, y):
        return 30 * x * y, x - 20 * y

    def traction(x, y):
        return 4 * x - y, 7 * x * y

    def displacement(x, y):
        return x**3 * y, x * y**2

    def gradient(x, y):
        return np.array([(3 * x**2 * y, x**3), (y**2, 2 * x * y)])

    ours, theirs, numbers = spaces
    edges = [
        ours.mesh.boundary_edges_where(lambda x, y: y == 1),
        ours.mesh.boundary_edges_where(lambda x, y: x == 1),
    ]
    data = force, displacement, traction, edges
    *u, temperature = np.random.default_rng(0).uniform(-1, 1, (3, theirs.N))
    our_u = np.column_stack(u)[numbers]
    slopes = np.array([grad(theirs.interpolate(values)) for values in u])
    stress = mu * (slopes + slopes.swapaxes(0, 1))
    stress[[0, 1], [0, 1]] += lam * (slopes[0, 0] + slopes[1, 1])
    if heated:
        others = np.random.default_rng(1).uniform(0, 1, len(ours.mesh.triangles))
        material = lam, mu, beta
        indicators = estimate_thermoelastic(
            ours, our_u, material, temperature[numbers], *data, temperature_indicators=others
        )
        pieces = skfem.Basis(theirs.mesh, LOWER[ours.degree], intorder=8)
        whole = theirs.interpolate(temperature)
        part = pieces.interpolate(pieces.project(whole))
        stress[[0, 1], [0, 1]] -= beta * part
        left_out = skfem.Functional(lambda w: (w["whole"] - w["part"]) ** 2)
        squares = left_out.elemental(pieces, whole=whole, part=part)
        # The area of the domain is 1.
        expected = beta**2 / (lam + mu) * (squares + others)
    else:
        indicators, expected = estimate_elastic(ours, our_u, (lam, mu), *data), 0
    for c in (0, 1):
        residuals, gaps = their_terms(
            theirs,
            u,
            stress[c],
            lambda x, y, c=c: force(x, y)[c],
            lambda x, y, c=c: traction(x, y)[c],
            lambda slopes, x, y, c=c: gradient(x, y)[c] - slopes[c],
            side_where(theirs.mesh, 1 - c),
        )
        expected = expected + residuals / (2 * mu) + 2 * (lam + mu) * gaps
    assert indicators == pytest.approx(expected, rel=1e-12)
