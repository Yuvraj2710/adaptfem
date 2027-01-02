"""Write the tables and figures of the README and of the docs from the files in results/."""

import hashlib
import re
from fractions import Fraction

import corner_singularity
import elastic_corner
import heated_corner
import matplotlib
import numpy as np
import records
from matplotlib.figure import Figure
from poisson_convergence import orders
from refinement import rate

ROOT = records.FOLDER.parent
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
FIGURES = ROOT / "docs" / "figures"

INK, MUTED, AXIS, GRID = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
COLORS = {1: "#257de0", 2: "#f47230"}
MARKS = {"linewidth": 2, "markersize": 9, "markeredgecolor": "white"}
BESIDE = {"textcoords": "offset points", "va": "center"}
# The errors of the heated body by the names that they have in its results file.
FIELDS = {"relative_energy_error": "stress", "relative_temperature_error": "temperature"}
STYLE = {
    "font.size": 10,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": MUTED,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.titlelocation": "left",
    "axes.titlesize": 11,
    "xtick.color": AXIS,
    "xtick.labelcolor": MUTED,
    "ytick.color": AXIS,
    "ytick.labelcolor": MUTED,
    "grid.color": GRID,
    # Without a fixed salt, the same figure would be a different file on every run.
    "svg.hashsalt": "adaptfem",
}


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


def order_column(rows, error):
    return "order", ["", *(f"{order:.3f}" for order in orders(rows, error))]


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
    heads = [f"{element}, {name}" for element in ("P1", "P2") for name in errors.values()]
    lines += ["| | " + " | ".join(heads) + " |", "|---|" + "---:|" * len(heads)]
    for case, meshes in record["data"].items():
        for mesh, results in meshes.items():
            last = [orders(results[k], error)[-1] for k in ("P1", "P2") for error in errors]
            cells = [f"{case.capitalize()}, {mesh} mesh", *(f"{order:.3f}" for order in last)]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join([*lines, "", origin(record)])


def thermoelastic_tables():
    return elasticity_tables("thermoelastic_convergence")


def free_expansion_table():
    """The false stress on the mesh with moved points, in units of E alpha times Delta T."""
    record = records.read("free_expansion")
    results = {case: meshes["perturbed"] for case, meshes in record["data"].items()}

    def percent(rows, form):
        return [f"{100 * row['stress']:{form}} %" for row in rows]

    columns = [("h", [f"{row['h']:.4f}" for row in results["plane strain"]["P1"]])]
    for case, elements in results.items():
        columns.append((f"P1, {case}", percent(elements["P1"], ".3g")))
        columns.append(order_column(elements["P1"], "stress"))
    columns.append(("P2, plane strain", percent(results["plane strain"]["P2"], ".0e")))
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
        columns.append((f"{element}, energy error", [*energy_cells(rows), ""]))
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
    lines = ["| At both surfaces | " + " | ".join(errors.values()) + " |", "|---|" + "---:|" * 4]
    for name, rows in surface_studies().items():
        last = [orders(rows, f"relative_{error}_error")[-1] for error in errors]
        lines.append(f"| {name.capitalize()} | " + " | ".join(f"{p:.3f}" for p in last) + " |")
    return "\n".join(lines)


def disk_table():
    """Both elements in plane stress on the finest mesh, and the exact stress."""
    results = records.read("hollow_cylinder")["data"]["cases"]["plane stress"]
    last = [results[element][-1] for element in ("P1", "P2")]
    measured = [order_column(results[element], "relative_energy_error") for element in ("P1", "P2")]
    columns = [
        ("", ["P1", "P2", "exact"]),
        ("energy error", [*energy_cells(last), ""]),
        ("order", [*(cells[-1] for _, cells in measured), ""]),
        *hoop_columns([*last, results["exact"]]),
    ]
    return "\n".join(table(columns))


def cantilever_tables():
    record = records.read("cantilever")
    lengths, deflections = record["data"]["slender_beams"].values()
    lines = ["| L / D | " + " | ".join(map(str, lengths)) + " |", "|---|" + "---:|" * len(lengths)]
    for name, values in deflections.items():
        lines.append(f"| {name} | " + " | ".join(f"{value:.4f}" for value in values) + " |")
    return "\n".join([*lines, "", origin(record)])


def refined_beam_table():
    """The deflection and the energy error on finer and finer meshes of one beam."""
    results = records.read("cantilever")["data"]["refinement"]
    squares = [str(row["rectangles_over_depth"]) for row in results["P1"]]
    columns = [("Squares over the depth", squares)]
    for element, rows in results.items():
        missing = [f"{100 * (1 - row['deflection']):.2g} %" for row in rows]
        columns += [
            (f"{element}, unknowns", [str(row["unknowns"]) for row in rows]),
            ("deflection too small by", missing),
            ("energy error", energy_cells(rows)),
            order_column(rows, "relative_energy_error"),
        ]
    return "\n".join(table(columns))


def energy_cells(rows):
    return [f"{100 * row['relative_energy_error']:.3g} %" for row in rows]


def stress_columns(rows):
    for point in ("top", "side"):
        yield f"stress at the {point}", [f"{row[f'stress_at_{point}']:.3f}" for row in rows]


def hole_table():
    record = records.read("plate_with_hole")
    results = record["data"]["circle"]
    columns = [("Edges at the hole", [str(row["edges_at_hole"]) for row in results["P1"]])]
    for element, rows in results.items():
        columns.append((f"{element}, energy error", energy_cells(rows)))
        columns += [order_column(rows, "relative_energy_error"), *stress_columns(rows)]
    return "\n".join([*table(columns), "", origin(record)])


def polygon_table():
    """The same for a polygon that does not change while the mesh is refined."""
    rows = records.read("plate_with_hole")["data"]["polygon"]["P2"]
    columns = [
        ("Edges at the hole", [str(row["edges_at_hole"]) for row in rows]),
        ("P2, energy error", energy_cells(rows)),
        ("estimated error", [f"{100 * row['relative_estimate']:.3g} %" for row in rows]),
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
    ratios = list(elements["P1"])
    lines = ["| Poisson's ratio | " + " | ".join(ratios) + " |", "|---|" + "---:|" * len(ratios)]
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
        lines += [f"| {element}, {name} | " + " | ".join(rows[name]) + " |" for name in rows]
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


def first_and_last_index(studies):
    """Each study comes with the name of the error to which its estimate belongs."""
    lines = ["| | P1, first mesh | P1, last mesh | P2, first mesh | P2, last mesh |"]
    lines += ["|---|" + "---:|" * 4]
    for name, (study, error) in studies.items():
        rows = [study[element][i] for element in ("P1", "P2") for i in (0, -1)]
        lines.append(f"| {name} | " + " | ".join(f"{index(row, error):.2f}" for row in rows) + " |")
    return "\n".join(lines)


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
    ratios = list(elements["P1"])
    lines = ["| Poisson's ratio | " + " | ".join(ratios) + " |", "|---|" + "---:|" * len(ratios)]
    for element, studies in elements.items():
        last = [index(rows[-1], "relative_energy_error") for rows in studies.values()]
        lines.append(f"| {element} | " + " | ".join(f"{value:.2f}" for value in last) + " |")
    return "\n".join(lines)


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
        errors.append((f"error of the {field}", [f"{100 * row[error]:.3g} %" for row in last]))
    lines = ["Rates at which the two errors fall:", "", *table(measured), ""]
    lines += ["Errors on the last mesh of every run:", "", *table(errors), ""]
    return "\n".join([*lines, origin(record)])


def expansion_table():
    """The estimate for the false stress in free expansion, divided by its error."""
    data = records.read("heated_corner")["data"]["free expansion"]
    triangles = [str(row["triangles"]) for row in data["P1"]]
    lines = ["| Triangles | " + " | ".join(triangles) + " |", "|---|" + "---:|" * len(triangles)]
    for element, rows in data.items():
        for name in heated_corner.FACTORS:
            cells = [f"{row[name] / row['energy_error']:.2f}" for row in rows]
            lines.append(f"| {element}, {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def with_usual_marking(data):
    return {"uniform": data["uniform"], "adaptive": data["adaptive, 0.5"]}


def rate_lines(data, rates, error, name, goal):
    """Measured rates, last meshes, and the unknowns that bring the error below a goal."""
    title = name[0].upper() + name[1:]
    lines = [
        "| Element | Refinement | Rate expected | Rate measured | Unknowns, last mesh "
        f"| {title}, last mesh | Unknowns for an {name} of {100 * goal:.0f} % |",
        "|---|---|" + "---:|" * 5,
    ]
    for element in ("P1", "P2"):
        for refinement, elements in data.items():
            rows = elements[element]
            last, enough = rows[-1], next(row for row in rows if row[error] < goal)
            cells = [element, refinement, written(rates[refinement][element])]
            cells += [f"{rate(rows, error):.3f}", str(last["unknowns"])]
            cells += [f"{100 * last[error]:.3g} %", str(enough["unknowns"])]
            lines.append("| " + " | ".join(cells) + " |")
    return lines


def written(power):
    """A rate as a simple fraction, if it is one."""
    fraction = Fraction(power).limit_denominator(9)
    return str(fraction) if abs(fraction - power) < 1e-9 else f"{power:.3f}"


def marking_table():
    """The measured rates for the singular stress with each marking fraction."""
    data, fractions = records.read("elastic_corner")["data"], elastic_corner.FRACTIONS
    lines = ["| Marking fraction | " + " | ".join(map(str, fractions)) + " |"]
    lines += ["|---|" + "---:|" * len(fractions)]
    for element, least in (("P1", 1000), ("P2", 1000), ("P2", 10_000)):
        runs = [data[f"adaptive, {fraction}"][element] for fraction in fractions]
        rates = [f"{rate(rows, 'relative_energy_error', least):.3f}" for rows in runs]
        lines.append(f"| {element}, more than {least} unknowns | " + " | ".join(rates) + " |")
    return "\n".join(lines)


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
        ("energy error", energy_cells(rows)),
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
    heads = [parameter.replace("_", " ").capitalize(), *(str(row[parameter]) for row in first)]
    lines = ["| " + " | ".join(heads) + " |", "|---|" + "---:|" * len(first)]
    for name, rows in studies.items():
        lines.append(f"| {name} | " + " | ".join(f"{index(row, error):.2f}" for row in rows) + " |")
    return lines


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


def poisson_figure(data):
    norms = {"l2_error": "$L^2$ norm of the error", "h1_error": "$H^1$ seminorm of the error"}
    figure = Figure(figsize=(8, 3.8), layout="constrained")
    panels = figure.subplots(1, 2, sharex=True, sharey=True)
    for panel, (error, title) in zip(panels, norms.items(), strict=True):
        panel.set(title=title, xscale="log", yscale="log", xlabel="longest edge h")
        panel.minorticks_off()
        panel.set_xticks([0.02, 0.05, 0.1, 0.2, 0.4], ["0.02", "0.05", "0.1", "0.2", "0.4"])
        panel.grid(axis="y", linewidth=0.8)
        for k, color in COLORS.items():
            rows = data["perturbed"][f"P{k}"]
            h, e = [row["h"] for row in rows], [row[error] for row in rows]
            panel.plot(h, e, "o-", color=color, **MARKS)
            panel.annotate(f"P{k}", (h[0], e[0]), (9, 0), **BESIDE)

            # A line with the expected slope, a little below the errors on the finest meshes.
            order = k + 1 if error == "l2_error" else k
            ends = [0.35 * e[-1] * (x / h[-1]) ** order for x in (h[-1], h[-3])]
            panel.plot([h[-1], h[-3]], ends, "--", color=MUTED, linewidth=1.5)
            panel.annotate(f"order {order}", (h[-3], ends[1]), (6, -2), color=MUTED, **BESIDE)
    return figure


def corner_figure(data):
    title = "Relative error in the $H^1$ seminorm"
    return rate_figure(data, corner_singularity.RATES, "relative_h1_error", title)


def elastic_corner_figure(data):
    data, title = with_usual_marking(data), "Relative error in the energy norm"
    return rate_figure(data, elastic_corner.RATES, "relative_energy_error", title)


def heated_corner_figure(data):
    """The errors of the stress and of the temperature, each with its own expected slopes."""
    figure = Figure(figsize=(8, 3.8), layout="constrained")
    panels = figure.subplots(1, 2, sharex=True, sharey=True)
    for panel, (error, rates) in zip(panels, heated_corner.RATES.items(), strict=True):
        panel.set_title(f"Relative error of the {FIELDS[error]}")
        draw_errors(panel, data, rates, error, {"P1, uniform": 5, "P2, uniform": -5})
    return figure


def rate_figure(data, rates, error, title):
    """The errors, and next to them the effectivity indices."""
    figure = Figure(figsize=(8, 3.8), layout="constrained")
    left, right = figure.subplots(1, 2, sharex=True)
    left.set_title(title)
    draw_errors(left, data, rates, error, {})
    right.set(title="Effectivity index", ylim=(0, 10))
    # The two lines for P1 almost coincide.
    shifts = {f"P{k}, {name}": 5 if name == "adaptive" else -5 for k in (1, 2) for name in rates}
    draw_runs(right, data, lambda row: index(row, error), shifts)
    return figure


def draw_runs(panel, data, value, shifts):
    """One line for each run, with the value of every row against its number of unknowns.

    shifts moves the names of lines up or down that end too close to each other.
    """
    panel.set(xscale="log", xlabel="unknowns N")
    panel.minorticks_off()
    panel.grid(axis="y", linewidth=0.8)
    for refinement, filled in {"uniform": False, "adaptive": True}.items():
        for k, color in COLORS.items():
            rows, name = data[refinement][f"P{k}"], f"P{k}, {refinement}"
            n, values = [row["unknowns"] for row in rows], [value(row) for row in rows]
            inside, edge = (color, "white") if filled else ("white", color)
            marks = MARKS | {"markersize": 6, "markerfacecolor": inside, "markeredgecolor": edge}
            panel.plot(n, values, "o-", color=color, **marks)
            panel.annotate(name, (n[-1], values[-1]), (8, shifts.get(name, 0)), **BESIDE)


def draw_errors(panel, data, rates, error, shifts):
    panel.set_yscale("log")
    draw_runs(panel, data, lambda row: row[error], shifts)
    # Lines with the expected slopes, next to the errors on the finest meshes.
    for refinement, k, gap in (("uniform", 1, 2), ("adaptive", 1, 0.6), ("adaptive", 2, 0.4)):
        row, power = data[refinement][f"P{k}"][-1], rates[refinement][f"P{k}"]
        n = row["unknowns"] * np.array([1 / 20, 1])
        line = gap * row[error] * (n / n[-1]) ** -power
        panel.plot(n, line, "--", color=MUTED, linewidth=1.5)
        label = f"$N^{{-{written(power)}}}$"
        panel.annotate(label, (n[-1], line[-1]), (8, 0), color=MUTED, **BESIDE)


def mesh_figure(data):
    figure = Figure(figsize=(8, 4.1), layout="constrained")
    for panel, (element, mesh) in zip(figure.subplots(1, 2), data.items(), strict=True):
        points = np.reshape(mesh["points"], (-1, 2))
        triangles = np.reshape(mesh["triangles"], (-1, 3))
        panel.triplot(*points.T, triangles, color=INK, linewidth=0.5)
        panel.set_title(f"{element}, {mesh['unknowns']} unknowns, {len(triangles)} triangles")
        panel.set_aspect("equal")
        panel.set_axis_off()
    return figure


# Each figure is drawn from the results file of the same name.
DRAWINGS = {
    "poisson_convergence": poisson_figure,
    "corner_singularity": corner_figure,
    "corner_meshes": mesh_figure,
    "elastic_corner": elastic_corner_figure,
    "hole_meshes": mesh_figure,
    "heated_corner": heated_corner_figure,
}


def draw(name, folder):
    with matplotlib.rc_context(STYLE):
        figure = DRAWINGS[name](records.read(name)["data"])
        source = f"results/{name}.json, SHA-256 {fingerprint(name)}"
        figure.savefig(folder / f"{name}.svg", metadata={"Date": None, "Source": source})


def fingerprint(name):
    """Identifies the results file that a figure was drawn from."""
    return hashlib.sha256((records.FOLDER / f"{name}.json").read_bytes()).hexdigest()


# Each name stands on one of the pages, between a marker for its beginning and one for its end.
TABLES = {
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
}
MARKED = re.compile(r"(<!-- begin (\w+) -->).*?(<!-- end \2 -->)", re.DOTALL)


def fill_in(text):
    """Replace what stands between the markers of each table."""
    return MARKED.sub(lambda found: f"{found[1]}\n\n{TABLES[found[2]]()}\n\n{found[3]}", text)


if __name__ == "__main__":
    for page in PAGES:
        page.write_text(fill_in(page.read_text()))
    FIGURES.mkdir(exist_ok=True)
    for name in DRAWINGS:
        draw(name, FIGURES)
