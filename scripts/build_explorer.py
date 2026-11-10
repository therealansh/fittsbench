"""Package the explorer for /projects/fittsbench/ in a new output directory."""
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "benchmark/web"
TABLES = (
    "predictions.csv", "conditions.csv",
    "table1_dataset_validation.csv", "table3_rq2_calibration.csv",
)


def build(output):
    html = (WEB / "index.html").read_text()
    base = re.search(r'^const BASE = "([^"]+)";', html, re.MULTILINE)
    if base is None:
        raise ValueError("Explorer BASE declaration changed; update the deployment builder")
    results = (WEB / base[1]).resolve()
    if not results.is_relative_to(ROOT):
        raise ValueError("Explorer data must come from this repository")
    for name in TABLES:
        if not (results / name).is_file():
            raise FileNotFoundError(results / name)
    # Refuse to overwrite an existing directory, including a source checkout.
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(WEB, output, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("tests", ".*", "__pycache__"))
    html = html.replace(base[0], 'const BASE = "./results/";')
    html = re.sub(r'// Served from the repository root,[\s\S]*?// final campaign[^\n]*\n',
                  '// Deployment copy; results are bundled beside this page.\n', html, count=1)
    (output / "index.html").write_text(html)
    (output / "results").mkdir()
    for name in TABLES:
        shutil.copyfile(results / name, output / "results" / name)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
