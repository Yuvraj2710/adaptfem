"""Write the tables and figures of the README and of the docs from the files in results/."""

import re

import records
from report_figures import DRAWINGS, draw
from report_tables import TABLES

ROOT = records.FOLDER.parent
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
FIGURES = ROOT / "docs" / "figures"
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
