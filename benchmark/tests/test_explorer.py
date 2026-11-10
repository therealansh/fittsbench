from pathlib import Path


def test_explorer_has_calibration_and_representation_views():
    html = Path("web/index.html").read_text()
    assert 'id="representation"' in html
    assert "same-anchor Fitts" in html
    assert "table3_rq2_calibration.csv" in html


def test_explorer_starts_on_a_complete_core_configuration():
    html = Path("web/index.html").read_text()
    assert 'selectIfPresent("dataset", "mackenzie")' in html
    assert 'selectIfPresent("anchors", "0")' in html
    assert 'selectIfPresent("version", "v1")' in html
    assert 'selectIfPresent("representation", "text")' in html
