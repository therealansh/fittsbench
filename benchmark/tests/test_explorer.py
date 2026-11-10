import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1] / "web"


def test_explorer_reads_the_final_campaign_results():
    html = (WEB / "index.html").read_text()
    assert '"../../experiments/glm-recheck-2026-11-07/results/"' in html
    assert "../results/" not in html.replace("../../experiments/glm-recheck-2026-11-07/results/", "")
    assert "No model runs yet" not in html


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js 18+ runs the explorer checks")
def test_explorer_loads_real_data_and_interactions():
    # Loads the real CSVs, replays all 288 archived calibration scores, and
    # exercises the controls, variants, RQ3, error-rate, off-grid and missing-file states.
    result = subprocess.run(["node", str(WEB / "tests/explorer.test.cjs")], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
