"""The tables of the pages, from the files in results/."""

from fractions import Fraction

import corner_singularity
import elastic_corner
import heated_corner
import records
from plate_with_hole import exact_stress
from poisson_convergence import orders
from refinement import rate

# The errors of the heated body by the names that they have in its results file.
FIELDS = {"relative_energy_error": "stress", "relative_temperature_error": "temperature"}


def origin(record):
    versions, processor = record["versions"], record["hardware"]["processor"]
    seed = "No random numbers" if record["seed"] is None else f"Seed {record['seed']}"
    return (
        f"{seed}, Python {versions['python']}, NumPy {versions['numpy']}, "
        f"SciPy {versions['scipy']}, {processor}."
    )


def table(columns):
    """The lines of a table whose columns are pairs of a heading and a list of cells."""
    heads, cells = zip(*columns, strict=True)
    lines = ["| " + " | ".join(heads) + " |", "|" + "---:|" * len(heads)]
    return lines + ["| " + " | ".join(row) + " |" for row in zip(*cells, strict=True)]


def named_rows(heads, rows, spec=""):
    """The lines of a table whose rows have names, with the format of its numbers."""
    lines = ["| " + " | ".join(map(str, heads)) + " |", "|---|" + "---:|" * (len(heads) - 1)]
    for name, cells in rows.items():
        lines.append("| " + " | ".join([name, *(format(cell, spec) for cell in cells)]) + " |")
    return lines


def percentages(rows, error="relative_energy_error"):
    """Three digits each, also if the last ones are zero."""
    return [f"{100 * row[error]:#.3g}%" for row in rows]


def order_column(rows, error, size="h"):
    return "order", ["", *(f"{order:.3f}" for order in orders(rows, error, size))]


def order_lines(results, errors):
    """The errors of P1 and P2 on a sequence of meshes with the orders between them."""
    columns = [("h", [f"{row['h']:.4f}" for row in results["P1"]])]
    for element in ("P1", "P2"):
        for error, name in errors.items():
            rows = results[element]
            columns.append((f"{element}, {name}", [f"{row[error]:.3e}" for row in rows]))
            columns.append(order_column(rows, error))
    return table(columns)


def poisson_tables():
    record = records.read("poisson_convergence")
    titles = {
        "perturbed": "Mesh with randomly moved interior points:",
        "structured": "Structured mesh:",
    }
    lines = []
    for mesh, title in titles.items():
        errors = {"l2_error": "L2", "h1_error": "H1"}
        lines += [title, "", *order_lines(record["data"][mesh], errors), ""]
    return "\n".join([*lines, origin(record)])


def elasticity_tables(name="elasticity_convergence"):
    """All errors for one of the cases, and only the last orders for the others."""
    record = records.read(name)
    errors = {"l2_error": "L2", "energy_error": "energy"}
    lines = ["Plane strain, mesh with randomly moved interior points:", ""]
    lines += [*order_lines(record["data"]["plane strain"]["perturbed"], errors), ""]
    lines += ["The orders between the last two meshes, for all four combinations:", ""]
    heads = ["", *(f"{element}, {name}" for element in ("P1", "P2") for name in errors.values())]
    last = {
        f"{case.capitalize()}, {mesh} mesh": [
            orders(results[k], error)[-1] for k in ("P1", "P2") for error in errors
        ]
        for case, meshes in record["data"].items()
        for mesh, results in meshes.items()
    }
    return "\n".join([*lines, *named_rows(heads, last, ".3f"), "", origin(record)])


def thermoelastic_tables():
    return elasticity_tables("thermoelastic_convergence")


def transient_tables():
    """The last orders in space, and the errors in time for shorter and shorter steps."""
    record = records.read("transient_convergence")
    errors = {
        "displacement_l2_error": "displacement, L2",
        "displacement_energy_error": "displacement, energy",
        "temperature_l2_error": "temperature, L2",
        "temperature_h1_error": "temperature, H1",
    }
    rows = {}
    for k in (1, 2):
        rows[f"P{k}, expected"] = [str(order) for order in (k + 1, k, k + 1, k)]
        for case, meshes in record["data"]["space"].items():
            for mesh, results in meshes.items():
                last = [orders(results[f"P{k}"], error)[-1] for error in errors]
                rows[f"P{k}, {case}, {mesh} mesh"] = [f"{order:.3f}" for order in last]
    lines = ["Orders between the last two meshes, without an error from the steps:", ""]
    lines += [*named_rows(["", *errors.values()], rows), ""]
    lines += ["The same for the temperature of the first state, in plane strain:", ""]
    rows = {
        f"P{k}, {mesh} mesh": [
            orders(results[f"P{k}"], f"first_temperature_{norm}_error")[-1] for norm in ("l2", "h1")
        ]
        for k in (1, 2)
        for mesh, results in record["data"]["space"]["plane strain"].items()
    }
    lines += [*named_rows(["", "L2", "H1"], rows, ".3f"), ""]
    lines += ["Error over the whole time, without an error from the mesh:", ""]
    cases = record["data"]["time"]
    columns = [("Steps", [str(row["steps"]) for row in cases["plane strain"]])]
    for case, results in cases.items():
        columns.append((case, [f"{row['error']:.3e}" for row in results]))
        columns.append(order_column(results, "error", "step"))
    return "\n".join([*lines, *table(columns), "", origin(record)])


def transient_index_table():
    """The estimate over time, divided by the error, and its two parts on three meshes."""
    data = records.read("transient_convergence")["data"]
    growing = {}
    for start, name in {"": "", "later_": ", without the first step"}.items():
        for case, meshes in data["space"].items():
            growing[f"Growing solution, {case}{name}"] = [
                meshes["perturbed"][f"P{k}"][i][f"{start}estimate"]
                / meshes["perturbed"][f"P{k}"][i][f"{start}error"]
                for k in (1, 2)
                for i in (0, -1)
            ]
    coarse = data["time"]["plane strain"]
    parts = {"steps": (coarse, "steps_estimate")}
    for name, rows in ({"4 by 4 squares": coarse} | data["time_on_finer_meshes"]).items():
        parts[f"mesh of {name}"] = rows, "mesh_estimate"
    parts["steps, by Ern and Meunier"] = coarse, "published_steps_estimate"
    decaying = {
        f"Part of the {name}": [f"{row[part] / row['error']:.2f}" for row in rows]
        for name, (rows, part) in parts.items()
    }
    lines = ["The whole estimate divided by the error, if the error comes from the mesh:", ""]
    lines += [*named_rows(FIRST_AND_LAST, growing, ".2f"), ""]
    lines += ["Each part divided by the error, if the error comes from the steps:", ""]
    return "\n".join([*lines, *named_rows(["Steps", *(row["steps"] for row in coarse)], decaying)])


def free_expansion_table():
    """The false stress on the mesh with moved points, in units of E alpha times Delta T."""
    record = records.read("free_expansion")
    results = {case: meshes["perturbed"] for case, meshes in record["data"].items()}

    columns = [("h", [f"{row['h']:.4f}" for row in results["plane strain"]["P1"]])]
    for case, elements in results.items():
        columns.append((f"P1, {case}", percentages(elements["P1"], "stress")))
        columns.append(order_column(elements["P1"], "stress"))
    round_off = [f"{100 * row['stress']:.0e}%" for row in results["plane strain"]["P2"]]
    columns.append(("P2, plane strain", round_off))
    return "\n".join([*table(columns), "", origin(record)])


def hoop_columns(rows):
    for name in ("inside", "outside"):
        yield f"hoop stress {name}", [f"{row[f'hoop_stress_{name}']:.4f}" for row in rows]


def cylinder_table():
    """Both elements in plane strain, with the exact stress in the last row."""
    record = records.read("hollow_cylinder")
    results = record["data"]["cases"]["plane strain"]
    edges = [str(row["edges_inside"]) for row in results["P1"]]
    columns = [("Edges at each surface", [*edges, "exact"])]
    for element in ("P1", "P2"):
        rows = results[element]
        _, measured = order_column(rows, "relative_energy_error")
        columns.append((f"{element}, energy error", [*percentages(rows), ""]))
        columns += [("order", [*measured, ""]), *hoop_columns([*rows, results["exact"]])]
    return "\n".join([*table(columns), "", origin(record)])


def surface_studies():
    """The results of P2 in plane strain for three conditions at the surfaces."""
    data = records.read("hollow_cylinder")["data"]
    return {
        "constant temperature, no traction": data["cases"]["plane strain"]["P2"],
        "exact temperature, no traction": data["surfaces"]["exact temperature"],
        "exact temperature and traction": data["surfaces"]["exact temperature and traction"],
    }


def cylinder_orders_table():
    """The orders between the last two meshes."""
    errors = {
        "temperature_l2": "temperature, L2",
        "temperature_h1": "temperature, H1",
        "displacement_l2": "displacement, L2",
        "energy": "stress, energy",
    }
    last = {
        name.capitalize(): [orders(rows, f"relative_{error}_error")[-1] for error in errors]
        for name, rows in surface_studies().items()
    }
    return "\n".join(named_rows(["At both surfaces", *errors.values()], last, ".3f"))


def disk_table():
    """Both elements in plane stress on the finest mesh, and the exact stress."""
    results = records.read("hollow_cylinder")["data"]["cases"]["plane stress"]
    last = [results[element][-1] for element in ("P1", "P2")]
    measured = [order_column(results[element], "relative_energy_error") for element in ("P1", "P2")]
    columns = [
        ("", ["P1", "P2", "exact"]),
        ("energy error", [*percentages(last), ""]),
        ("order", [*(cells[-1] for _, cells in measured), ""]),
        *hoop_columns([*last, results["exact"]]),
    ]
    return "\n".join(table(columns))


def cantilever_tables():
    record = records.read("cantilever")
    lengths, deflections = record["data"]["slender_beams"].values()
    lines = named_rows(["L / D", *lengths], deflections, ".4f")
    return "\n".join([*lines, "", origin(record)])


def refined_beam_table():
    """The deflection and the energy error on finer and finer meshes of one beam."""
    results = records.read("cantilever")["data"]["refinement"]
    squares = [str(row["rectangles_over_depth"]) for row in results["P1"]]
    columns = [("Squares over the depth", squares)]
    for element, rows in results.items():
        missing = [f"{100 * (1 - row['deflection']):.2g}%" for row in rows]
        columns += [
            (f"{element}, unknowns", [str(row["unknowns"]) for row in rows]),
            ("deflection too small by", missing),
            ("energy error", percentages(rows)),
            order_column(rows, "relative_energy_error"),
        ]
    return "\n".join(table(columns))


def stress_columns(rows):
    for point in ("top", "side"):
        yield f"stress at the {point}", [f"{row[f'stress_at_{point}']:.3f}" for row in rows]


def hole_table():
    record = records.read("plate_with_hole")
    results = record["data"]["circle"]
    columns = [("Edges at the hole", [str(row["edges_at_hole"]) for row in results["P1"]])]
    for element, rows in results.items():
        columns.append((f"{element}, energy error", percentages(rows)))
        columns += [order_column(rows, "relative_energy_error"), *stress_columns(rows)]
    return "\n".join([*table(columns), "", origin(record)])


def polygon_table():
    """The same for a polygon that does not change while the mesh is refined."""
    rows = records.read("plate_with_hole")["data"]["polygon"]["P2"]
    columns = [
        ("Edges at the hole", [str(row["edges_at_hole"]) for row in rows]),
        ("P2, energy error", percentages(rows)),
        ("estimated error", percentages(rows, "relative_estimate")),
    ]
    return "\n".join(table([*columns, *stress_columns(rows)]))


def incompressible_table():
    """Errors on the finest mesh for each value of Poisson's ratio, in plane strain."""
    record = records.read("incompressible")
    return ratio_table(record, record["data"]["plane strain"])


def thermal_incompressible_table():
    """The same for the heated cylinder, and its hoop stress."""
    record = records.read("thermal_incompressible")
    hoop_stress = {
        "hoop stress": "hoop_stress",
        "hoop stress, whole temperature": "hoop_stress_with_whole_temperature",
    }
    return ratio_table(record, record["data"], hoop_stress)


def ratio_table(record, elements, more_rows=()):
    """One column for each value of Poisson's ratio. more_rows gives keys of the data by name."""
    all_rows = {}
    for element, studies in elements.items():
        last = [rows[-1] for rows in studies.values()]
        measured = [orders(rows, "relative_energy_error")[-1] for rows in studies.values()]
        rows = {
            "energy norm": [f"{row['relative_energy_error']:#.3g}" for row in last],
            "energy norm, order": [f"{order:.2f}" for order in measured],
            "stress": [f"{row['relative_stress_error']:#.3g}" for row in last],
            "stress at the centers": [
                f"{row['relative_stress_error_at_centers']:#.3g}" for row in last
            ],
        }
        for name, key in dict(more_rows).items():
            rows[name] = [f"{row[key]:#.4g}" for row in last]
        all_rows |= {f"{element}, {name}": cells for name, cells in rows.items()}
    lines = named_rows(["Poisson's ratio", *elements["P1"]], all_rows)
    return "\n".join([*lines, "", origin(record)])


def index_table():
    """The estimated error divided by the true one, on the first and the last mesh of a study."""
    smooth = records.read("poisson_convergence")["data"]
    singular = records.read("corner_singularity")["data"]
    studies = {
        "Smooth solution, moved points": smooth["perturbed"],
        "Smooth solution, structured mesh": smooth["structured"],
        "Singular solution, uniform refinement": singular["uniform"],
        "Singular solution, adaptive refinement": singular["adaptive"],
    }
    return first_and_last_index({name: (study, "h1_error") for name, study in studies.items()})


def elastic_index_table():
    smooth = records.read("elasticity_convergence")["data"]
    hole = records.read("plate_with_hole")["data"]
    singular = with_usual_marking(records.read("elastic_corner")["data"])
    studies = {
        f"Smooth displacement, {name}": (study["perturbed"], "energy_error")
        for name, study in smooth.items()
    }
    for name, study in {
        "Plate with a hole, uniform refinement": hole["circle"],
        "Plate with a hole, adaptive refinement": hole["adaptive"],
        "Singular stress, uniform refinement": singular["uniform"],
        "Singular stress, adaptive refinement": singular["adaptive"],
    }.items():
        studies[name] = study, "relative_energy_error"
    return first_and_last_index(studies)


def thermal_index_table():
    """The same for the thermal stress, without and with the error of the temperature."""
    smooth = records.read("thermoelastic_convergence")["data"]
    corner = records.read("heated_corner")["data"]
    studies = {f"Smooth problem, {case}": study["perturbed"] for case, study in smooth.items()}
    studies |= {f"Heated corner, {name} meshes": corner[name] for name in ("uniform", "adaptive")}
    errors = {
        "stress": "relative_energy_error",
        "stress and temperature": "relative_combined_error",
    }
    return first_and_last_index(
        {
            f"{study}, {name}": (elements, error)
            for study, elements in studies.items()
            for name, error in errors.items()
        }
    )


FIRST_AND_LAST = ["", "P1, first mesh", "P1, last mesh", "P2, first mesh", "P2, last mesh"]


def first_and_last_index(studies):
    """Each study comes with the name of the error to which its estimate belongs."""
    rows = {
        name: [index(study[element][i], error) for element in ("P1", "P2") for i in (0, -1)]
        for name, (study, error) in studies.items()
    }
    return "\n".join(named_rows(FIRST_AND_LAST, rows, ".2f"))


def index(row, error):
    """The effectivity index. Both the error and the estimate are relative, or none of them is."""
    if "relative_estimate" in row:
        return row["relative_estimate"] / row[error]
    return row["estimate"] / row[error.removeprefix("relative_")]


def incompressible_index_table():
    return ratio_index_table(records.read("incompressible")["data"]["plane strain"])


def thermal_incompressible_index_table():
    return ratio_index_table(records.read("thermal_incompressible")["data"])


def ratio_index_table(elements):
    """The effectivity index for each value of Poisson's ratio on the finest mesh."""
    last = {
        element: [index(rows[-1], "relative_energy_error") for rows in studies.values()]
        for element, studies in elements.items()
    }
    return "\n".join(named_rows(["Poisson's ratio", *elements["P1"]], last, ".2f"))


def corner_table():
    record = records.read("corner_singularity")
    rates = corner_singularity.RATES
    lines = rate_lines(record["data"], rates, "relative_h1_error", "H1 error", 0.02)
    return "\n".join([*lines, "", origin(record)])


def elastic_corner_table():
    record = records.read("elastic_corner")
    data, rates = with_usual_marking(record["data"]), elastic_corner.RATES
    lines = rate_lines(data, rates, "relative_energy_error", "energy error", 0.05)
    return "\n".join([*lines, "", origin(record)])


def heated_corner_tables():
    """The measured rates of both errors, and their size on the last mesh."""
    record = records.read("heated_corner")
    runs = {
        f"{element}, {name}": (name, element, record["data"][name][element])
        for element in ("P1", "P2")
        for name in heated_corner.RUNS
    }
    measured, errors = [("Refinement", list(runs))], [("Refinement", list(runs))]
    last = [rows[-1] for *_, rows in runs.values()]
    errors.append(("unknowns", [str(row["unknowns"]) for row in last]))
    for error, field in FIELDS.items():
        rates = heated_corner.RATES[error]
        expected = [
            written(rates[name][k]) if name in rates else "" for name, k, _ in runs.values()
        ]
        measured.append((f"{field}, expected", expected))
        measured.append(("measured", [f"{rate(rows, error):.3f}" for *_, rows in runs.values()]))
        errors.append((f"error of the {field}", percentages(last, error)))
    lines = ["Rates at which the two errors fall:", "", *table(measured), ""]
    lines += ["Errors on the last mesh of every run:", "", *table(errors), ""]
    return "\n".join([*lines, origin(record)])


def expansion_table():
    """The estimate for the false stress in free expansion, divided by its error."""
    data = records.read("heated_corner")["data"]["free expansion"]
    indices = {
        f"{element}, {name}": [row[name] / row["energy_error"] for row in rows]
        for element, rows in data.items()
        for name in heated_corner.FACTORS
    }
    heads = ["Triangles", *(row["triangles"] for row in data["P1"])]
    return "\n".join(named_rows(heads, indices, ".2f"))


def with_usual_marking(data):
    return {"uniform": data["uniform"], "adaptive": data["adaptive, 0.5"]}


def rate_lines(data, rates, error, name, goal):
    """Measured rates, last meshes, and the unknowns that bring the error below a goal."""
    title = name[0].upper() + name[1:]
    lines = [
        "| Element | Refinement | Rate expected | Rate measured | Unknowns, last mesh "
        f"| {title}, last mesh | Unknowns for an {name} of {100 * goal:.0f}% |",
        "|---|---|" + "---:|" * 5,
    ]
    for element in ("P1", "P2"):
        for refinement, elements in data.items():
            rows = elements[element]
            last, enough = rows[-1], next(row for row in rows if row[error] < goal)
            cells = [element, refinement, written(rates[refinement][element])]
            cells += [f"{rate(rows, error):.3f}", str(last["unknowns"])]
            cells += [*percentages([last], error), str(enough["unknowns"])]
            lines.append("| " + " | ".join(cells) + " |")
    return lines


def written(power):
    """A rate as a simple fraction, if it is one."""
    fraction = Fraction(power).limit_denominator(9)
    return str(fraction) if abs(fraction - power) < 1e-9 else f"{power:.3f}"


def marking_table():
    """The measured rates for the singular stress with each marking fraction."""
    data, fractions = records.read("elastic_corner")["data"], elastic_corner.FRACTIONS
    rates = {}
    for element, least in (("P1", 1000), ("P2", 1000), ("P2", 10_000)):
        runs = [data[f"adaptive, {fraction}"][element] for fraction in fractions]
        rates[f"{element}, more than {least} unknowns"] = [
            rate(rows, "relative_energy_error", least) for rows in runs
        ]
    return "\n".join(named_rows(["Marking fraction", *fractions], rates, ".3f"))


def adaptive_hole_table():
    """Uniform and adaptive refinement on the first meshes with more than 8000 unknowns."""
    data = records.read("plate_with_hole")["data"]
    runs = {
        f"{element}, {name}": data[study][element]
        for element in ("P1", "P2")
        for name, study in (("uniform", "circle"), ("adaptive", "adaptive"))
    }
    rows = [next(row for row in run if row["unknowns"] > 8000) for run in runs.values()]
    columns = [
        ("Refinement", list(runs)),
        ("rate", [f"{rate(run, 'relative_energy_error'):.3f}" for run in runs.values()]),
        ("unknowns", [str(row["unknowns"]) for row in rows]),
        ("energy error", percentages(rows)),
        *stress_columns(rows),
    ]
    return "\n".join(table(columns))


def cylinder_index_table():
    """The effectivity index for the stress of the heated cylinder on every mesh."""
    results = records.read("hollow_cylinder")["data"]["cases"]["plane strain"]
    studies = {"P1, constant temperature, no traction": results["P1"]}
    studies |= {f"P2, {name}": rows for name, rows in surface_studies().items()}
    return "\n".join(index_lines(studies, "edges_inside", "relative_energy_error"))


def index_lines(studies, parameter=None, error="h1_error"):
    """The effectivity index for each value of a parameter, which is the first one of a row."""
    first = next(iter(studies.values()))
    parameter = parameter or next(iter(first[0]))
    heads = [parameter.replace("_", " ").capitalize(), *(row[parameter] for row in first)]
    indices = {name: [index(row, error) for row in rows] for name, rows in studies.items()}
    return named_rows(heads, indices, ".2f")


def boundary_table():
    return "\n".join(index_lines(records.read("estimator_limits")["data"]["boundary_values"]))


def limits_tables():
    record = records.read("estimator_limits")
    titles = {
        "stretched_triangles": "Stretched triangles:",
        "part_of_the_domain": "L-shaped domain without the square at the corner, uniform meshes:",
    }
    lines = []
    for case, title in titles.items():
        lines += [title, "", *index_lines(record["data"][case]), ""]
    return "\n".join([*lines, origin(record)])


def smooth_summary():
    """The orders between the last two meshes with moved points, in plane strain."""
    poisson, elastic, heated = (
        records.read(f"{name}_convergence")["data"]
        for name in ("poisson", "elasticity", "thermoelastic")
    )
    studies = {
        "Poisson equation": (poisson, "h1_error"),
        "Elasticity": (elastic["plane strain"], "energy_error"),
        "Thermo-elasticity": (heated["plane strain"], "energy_error"),
    }
    rows = {"Expected": [str(order) for k in (1, 2) for order in (k + 1, k)]}
    for name, (meshes, energy) in studies.items():
        results = meshes["perturbed"]
        last = [orders(results[k], e)[-1] for k in ("P1", "P2") for e in ("l2_error", energy)]
        rows[name] = [f"{order:.3f}" for order in last]
    return "\n".join(named_rows(["", "P1, L2", "P1, energy", "P2, L2", "P2, energy"], rows))


def corner_summary():
    """The measured rates, with the expected ones in parentheses."""
    poisson = records.read("corner_singularity")["data"]
    elastic = with_usual_marking(records.read("elastic_corner")["data"])
    heated = records.read("heated_corner")["data"]
    studies = {
        "Poisson equation": (poisson, "relative_h1_error", corner_singularity.RATES),
        "Elasticity": (elastic, "relative_energy_error", elastic_corner.RATES),
    }
    for error, field in FIELDS.items():
        studies[f"Thermo-elasticity, {field}"] = heated, error, heated_corner.RATES[error]
    runs = [(k, name) for k in ("P1", "P2") for name in ("uniform", "adaptive")]
    rows = {
        study: [f"{rate(data[name][k], error):.3f} ({written(rates[name][k])})" for k, name in runs]
        for study, (data, error, rates) in studies.items()
    }
    return "\n".join(named_rows(["", *(f"{k}, {name}" for k, name in runs)], rows))


def value_summary():
    """Computed values divided by the exact ones, on the finest meshes except for the beam."""
    hole = records.read("plate_with_hole")["data"]["circle"]
    cylinder = records.read("hollow_cylinder")["data"]["cases"]["plane strain"]
    heated = records.read("thermal_incompressible")["data"]
    lengths, beams = records.read("cantilever")["data"]["slender_beams"].values()
    ratio, mesh = list(heated["P1"])[-1], "16 by 2 rectangles"
    rows = {}
    for point, exact in {"top": exact_stress(0, 1)[0], "side": exact_stress(1, 0)[1]}.items():
        rows[f"Plate with a hole, stress at the {point} of the hole"] = [
            hole[k][-1][f"stress_at_{point}"] / exact for k in ("P1", "P2")
        ]
    for surface, side in (("inner", "inside"), ("outer", "outside")):
        key = f"hoop_stress_{side}"
        rows[f"Heated cylinder, hoop stress at the {surface} surface"] = [
            cylinder[k][-1][key] / cylinder["exact"][key] for k in ("P1", "P2")
        ]
    rows[f"Heated cylinder with $\\nu = {ratio}$, hoop stress at the inner surface"] = [
        heated[k][ratio][-1]["hoop_stress"] for k in ("P1", "P2")
    ]
    rows[f"Cantilever with $L / D = {lengths[-1]}$, {mesh}, deflection"] = [
        beams[f"{k}, {mesh}"][-1] for k in ("P1", "P2")
    ]
    return "\n".join(
        named_rows(["Computed value divided by the exact one", "P1", "P2"], rows, "#.4g")
    )


def index_summary():
    """The smallest and the largest effectivity index over all meshes of some studies."""
    poisson = [*records.read("poisson_convergence")["data"].values()]
    poisson += records.read("corner_singularity")["data"].values()
    elastic, heated = (
        [mesh for case in records.read(name)["data"].values() for mesh in case.values()]
        for name in ("elasticity_convergence", "thermoelastic_convergence")
    )
    elastic += records.read("elastic_corner")["data"].values()
    hole, corner = (records.read(name)["data"] for name in ("plate_with_hole", "heated_corner"))
    elastic += [hole["circle"], hole["adaptive"]]
    heated += [corner["uniform"], corner["adaptive"]]
    cylinder = records.read("hollow_cylinder")["data"]["cases"].values()
    locking = records.read("incompressible")["data"]["plane strain"]
    ratio = list(locking["P1"])[-1]
    stretched = records.read("estimator_limits")["data"]["stretched_triangles"]
    studies = {
        "Poisson equation": ("relative_h1_error", poisson),
        "Elasticity": ("relative_energy_error", elastic),
        "Thermo-elasticity, error of stress and temperature": ("relative_combined_error", heated),
        "Thermo-elasticity, error of the stress alone": ("relative_energy_error", heated),
        "Heated cylinder, error of the stress alone": ("relative_energy_error", cylinder),
        f"Elasticity with $\\nu = {ratio}$": (
            "relative_energy_error",
            [{k: runs[ratio] for k, runs in locking.items()}],
        ),
        "Poisson equation, stretched triangles": (
            "relative_h1_error",
            [{name[:2]: rows} for name, rows in stretched.items()],
        ),
    }
    spans = {}
    for name, (error, results) in studies.items():
        spans[name] = []
        for k in ("P1", "P2"):
            values = [index(row, error) for study in results for row in study.get(k, ())]
            spans[name].append(f"{min(values):.2f} to {max(values):.2f}")
    return "\n".join(named_rows(["Estimated error divided by the true one", "P1", "P2"], spans))


def example_output():
    """What the example in the README prints. tests/test_readme.py runs it and compares the two."""
    lines = []
    for row in records.read("corner_singularity")["data"]["adaptive"]["P2"]:
        lines.append(f"{row['triangles']} triangles, estimated error {row['estimate']:.4f}")
        if row["estimate"] < 0.1:
            return "\n".join(["```text", *lines, "```"])


def load_tables():
    """The errors for the second coupling number, and the largest temperatures for all of them."""
    record = records.read("sudden_load")
    data = record["data"]
    _, middle, _ = numbers = list(data["exact"])
    rows = {}
    for element in ("P1", "P2"):
        runs = data[element][middle]
        columns = [[str(row["steps"]) for row in runs]]
        for error in ("temperature_error", "force_error"):
            columns += [percentages(runs, error), order_column(runs, error, "step")[1]]
        for run, cells in zip(runs, zip(*columns, strict=True), strict=True):
            rows[f"{element}, {run['squares']} by {run['squares']} squares"] = cells
    heads = ["", "steps", "temperature at the center", "order", "force on the plate", "order"]
    lines = [f"Largest errors after the start for the coupling number {middle}:", ""]
    lines += [*named_rows(heads, rows), "", "Largest temperature at the center:", ""]
    found = {"exact": data["exact"]}
    found |= {k: {number: data[k][number][-1] for number in numbers} for k in ("P1", "P2")}
    rows = {}
    for name, key in {
        "divided by $T_s$": "largest_temperature",
        "at $c t$": "time_of_largest",
    }.items():
        for solution, peaks in found.items():
            rows[f"{solution}, {name}"] = [f"{peaks[number][key]:.4f}" for number in numbers]
    lines += named_rows(["Coupling number", *numbers], rows)
    return "\n".join([*lines, "", origin(record)])


# Each name stands on one of the pages, between a marker for its beginning and one for its end.
TABLES = {
    "smooth_summary": smooth_summary,
    "corner_summary": corner_summary,
    "value_summary": value_summary,
    "index_summary": index_summary,
    "example": example_output,
    "poisson_convergence": poisson_tables,
    "effectivity_index": index_table,
    "boundary_values": boundary_table,
    "corner_singularity": corner_table,
    "estimator_limits": limits_tables,
    "elasticity_convergence": elasticity_tables,
    "cantilever": cantilever_tables,
    "refined_beam": refined_beam_table,
    "incompressible": incompressible_table,
    "plate_with_hole": hole_table,
    "polygon": polygon_table,
    "elastic_index": elastic_index_table,
    "incompressible_index": incompressible_index_table,
    "elastic_corner": elastic_corner_table,
    "marking": marking_table,
    "adaptive_hole": adaptive_hole_table,
    "thermoelastic_convergence": thermoelastic_tables,
    "free_expansion": free_expansion_table,
    "hollow_cylinder": cylinder_table,
    "cylinder_orders": cylinder_orders_table,
    "disk": disk_table,
    "thermal_incompressible": thermal_incompressible_table,
    "thermal_index": thermal_index_table,
    "cylinder_index": cylinder_index_table,
    "thermal_incompressible_index": thermal_incompressible_index_table,
    "heated_corner": heated_corner_tables,
    "free_expansion_index": expansion_table,
    "transient_convergence": transient_tables,
    "transient_index": transient_index_table,
    "sudden_load": load_tables,
}
