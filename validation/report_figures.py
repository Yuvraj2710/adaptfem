"""The figures of the pages, from the files in results/."""

import hashlib

import corner_singularity
import elastic_corner
import heated_corner
import matplotlib
import numpy as np
import records
from matplotlib.figure import Figure
from report_tables import FIELDS, index, with_usual_marking, written

INK, MUTED, AXIS, GRID = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
COLORS = {1: "#257de0", 2: "#f47230"}
MARKS = {"linewidth": 2, "markersize": 9, "markeredgecolor": "white"}
BESIDE = {"textcoords": "offset points", "va": "center"}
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
    # With a fixed aspect ratio, the first layout cuts off the titles. This makes a second one.
    figure.draw_without_rendering()
    return figure


def load_figure(data):
    """The temperature at the center over time, and along the block at some of the times."""
    figure = Figure(figsize=(8, 3.8), layout="constrained")
    left, right = figure.subplots(1, 2)
    left.set(title="At the center, for three coupling numbers", xlabel="time $c t$")
    left.set_ylabel("temperature divided by $T_s$")
    right.set(title="Along the block, at four times $c t$", xlabel="x")
    marks = {"color": COLORS[2]} | MARKS | {"markersize": 6}
    curves = [(left, number, data["history"]["time"], 4) for number in data["exact"]]
    curves += [(right, time, data["profiles"]["x"], 2) for time in data["profiles"] if time != "x"]
    for panel, name, x, every in curves:
        values = data["history" if panel is left else "profiles"][name]
        panel.plot(x, values["exact"], color=MUTED, linewidth=1.5)
        panel.plot(x[::every], values["computed"][::every], "o", **marks)
        # The lines of the left panel are named at their ends, and the others where they have most
        # space between them.
        place = -1 if panel is left else np.argmin(np.abs(np.subtract(values["exact"], 0.7)))
        shift = (8, 0) if panel is left else (5, 9)
        panel.annotate(name, (x[place], values["exact"][place]), shift, **BESIDE)
    for panel in (left, right):
        panel.grid(axis="y", linewidth=0.8)
    return figure


# Each figure is drawn from the results file of the same name.
DRAWINGS = {
    "poisson_convergence": poisson_figure,
    "corner_singularity": corner_figure,
    "corner_meshes": mesh_figure,
    "elastic_corner": elastic_corner_figure,
    "hole_meshes": mesh_figure,
    "heated_corner": heated_corner_figure,
    "sudden_load": load_figure,
}


def draw(name, folder):
    with matplotlib.rc_context(STYLE):
        figure = DRAWINGS[name](records.read(name)["data"])
        source = f"results/{name}.json, SHA-256 {fingerprint(name)}"
        figure.savefig(folder / f"{name}.svg", metadata={"Date": None, "Source": source})


def fingerprint(name):
    """Identifies the results file that a figure was drawn from."""
    return hashlib.sha256((records.FOLDER / f"{name}.json").read_bytes()).hexdigest()
