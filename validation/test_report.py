import re

import pytest
import report
from report_figures import fingerprint


def test_tables_belong_to_the_stored_results():
    for page in report.PAGES:
        text = page.read_text()
        assert report.fill_in(text) == text, page.name


def test_every_table_stands_on_one_page():
    text = "".join(page.read_text() for page in report.PAGES)
    assert sorted(name for _, name, _ in report.MARKED.findall(text)) == sorted(report.TABLES)


def names_of_headings(page):
    """The names by which links can point to the headings of a page on GitHub."""
    headings = re.findall(r"^#+ (.*)$", page.read_text(), re.MULTILINE)
    return [re.sub(r"[^\w -]", "", heading.lower()).replace(" ", "-") for heading in headings]


def test_links_lead_to_files_and_headings_that_exist():
    for page in report.PAGES:
        links = re.findall(r"\]\(([^)]+)\)", page.read_text())
        for link in (link for link in links if not link.startswith("http")):
            path, _, heading = link.partition("#")
            target = page.parent / path if path else page
            assert target.exists(), f"{link} in {page.name}"
            assert not heading or heading in names_of_headings(target), f"{link} in {page.name}"


@pytest.mark.parametrize("name", report.DRAWINGS)
def test_figure_belongs_to_the_stored_results(tmp_path, name):
    report.draw(name, tmp_path)
    for folder in (report.FIGURES, tmp_path):
        assert fingerprint(name) in (folder / f"{name}.svg").read_text()
