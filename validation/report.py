"""Write the tables and figures of the README from the files in results/."""

import hashlib

import matplotlib
import records
from matplotlib.figure import Figure
from poisson_convergence import orders

README = records.FOLDER.parent / "README.md"
FIGURES = records.FOLDER.parent / "docs" / "figures"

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


def origin(record):
    versions, processor = record["versions"], record["hardware"]["processor"]
    return (
        f"Seed {record['seed']}, Python {versions['python']}, NumPy {versions['numpy']}, "
        f"SciPy {versions['scipy']}, {processor}."
    )


def poisson_tables():
    record = records.read("poisson_convergence")
    titles = {
        "perturbed": "Mesh with randomly moved interior points:",
        "structured": "Structured mesh:",
    }
    lines = []
    for mesh, title in titles.items():
        results = record["data"][mesh]
        columns = [[f"{row['h']:.4f}" for row in results["P1"]]]
        for element in ("P1", "P2"):
            for error in ("l2_error", "h1_error"):
                rows = results[element]
                columns.append([f"{row[error]:.3e}" for row in rows])
                columns.append(["", *(f"{order:.3f}" for order in orders(rows, error))])
        lines += [title, ""]
        lines += ["| h | P1, L2 | order | P1, H1 | order | P2, L2 | order | P2, H1 | order |"]
        lines += ["|" + "---:|" * len(columns)]
        lines += ["| " + " | ".join(cells) + " |" for cells in zip(*columns, strict=True)] + [""]
    return "\n".join([*lines, origin(record)])


def index_table():
    """The estimated error divided by the true one, on the first and the last mesh of a study."""
    data = records.read("poisson_convergence")["data"]
    studies = {
        "Smooth solution, moved points": data["perturbed"],
        "Smooth solution, structured mesh": data["structured"],
    }
    lines = ["| | P1, first mesh | P1, last mesh | P2, first mesh | P2, last mesh |"]
    lines += ["|---|" + "---:|" * 4]
    for name, study in studies.items():
        rows = [study[element][i] for element in ("P1", "P2") for i in (0, -1)]
        index = [f"{row['estimate'] / row['h1_error']:.2f}" for row in rows]
        lines.append(f"| {name} | " + " | ".join(index) + " |")
    return "\n".join(lines)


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


# Each figure is drawn from the results file of the same name.
DRAWINGS = {"poisson_convergence": poisson_figure}


def draw(name, folder):
    with matplotlib.rc_context(STYLE):
        figure = DRAWINGS[name](records.read(name)["data"])
        source = f"results/{name}.json, SHA-256 {fingerprint(name)}"
        figure.savefig(folder / f"{name}.svg", metadata={"Date": None, "Source": source})


def fingerprint(name):
    """Identifies the results file that a figure was drawn from."""
    return hashlib.sha256((records.FOLDER / f"{name}.json").read_bytes()).hexdigest()


def fill_in(text):
    """Replace what stands between the markers of each table."""
    tables_of = {"poisson_convergence": poisson_tables, "effectivity_index": index_table}
    for name, tables in tables_of.items():
        begin, end = f"<!-- begin {name} -->", f"<!-- end {name} -->"
        before, rest = text.split(begin)
        _, after = rest.split(end)
        text = f"{before}{begin}\n\n{tables()}\n\n{end}{after}"
    return text


if __name__ == "__main__":
    README.write_text(fill_in(README.read_text()))
    FIGURES.mkdir(exist_ok=True)
    for name in DRAWINGS:
        draw(name, FIGURES)
