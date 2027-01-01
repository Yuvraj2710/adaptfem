import pytest
import report


def test_readme_tables_belong_to_the_stored_results():
    text = report.README.read_text()
    assert report.fill_in(text) == text


@pytest.mark.parametrize("name", report.DRAWINGS)
def test_figure_belongs_to_the_stored_results(tmp_path, name):
    report.draw(name, tmp_path)
    for folder in (report.FIGURES, tmp_path):
        assert report.fingerprint(name) in (folder / f"{name}.svg").read_text()
