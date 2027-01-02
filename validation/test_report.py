import pytest
import report


def test_tables_belong_to_the_stored_results():
    for page in report.PAGES:
        text = page.read_text()
        assert report.fill_in(text) == text, page.name


def test_every_table_stands_on_one_page():
    text = "".join(page.read_text() for page in report.PAGES)
    assert sorted(name for _, name, _ in report.MARKED.findall(text)) == sorted(report.TABLES)


@pytest.mark.parametrize("name", report.DRAWINGS)
def test_figure_belongs_to_the_stored_results(tmp_path, name):
    report.draw(name, tmp_path)
    for folder in (report.FIGURES, tmp_path):
        assert report.fingerprint(name) in (folder / f"{name}.svg").read_text()
