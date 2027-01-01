import report


def test_readme_tables_belong_to_the_stored_results():
    text = report.README.read_text()
    assert report.fill_in(text) == text


def test_figure_belongs_to_the_stored_results(tmp_path):
    report.poisson_figure(tmp_path / "poisson_convergence.svg")
    for folder in (report.FIGURES, tmp_path):
        figure = (folder / "poisson_convergence.svg").read_text()
        assert report.fingerprint("poisson_convergence") in figure
