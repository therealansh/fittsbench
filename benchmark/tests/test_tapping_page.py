from pathlib import Path


def test_personal_device_page_is_local_and_exports_schema_v2():
    html = Path("web/tapping.html").read_text()
    assert "Nothing is uploaded" in html
    assert "fetch(" not in html
    assert "schema_version:2" in html
    assert "participant_id:" in html
    assert "px_per_mm" in html
    assert "trials:state.trials" in html


def test_personal_device_page_has_six_conditions_and_fifteen_trials_each():
    html = Path("web/tapping.html").read_text()
    assert "[32, 48]" in html
    assert "[4, 8, 12]" in html
    assert "TRIALS_PER_CONDITION = 15" in html
    assert 'max="90"' in html


def test_participant_flow_explains_consent_progress_and_download():
    html = Path("web/tapping.html").read_text()
    assert 'id="consent"' in html
    assert "crypto.getRandomValues" in html
    assert "90 recorded attempts" in html
    assert 'id="overall"' in html
    assert 'id="done"' in html
    assert "Download session file" in html
