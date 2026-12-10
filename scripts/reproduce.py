"""Rebuild the study offline in a separate folder, then compare its numerical tables."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = Path('experiments/glm-recheck-2026-11-07')
AUDIT = Path('results/final-audit-2026-11-07')
# All analysis workers deny network connections, even when API keys are set.
OFFLINE = '''import runpy, socket, sys
def blocked(*args, **kwargs):
    raise RuntimeError("Network access is disabled during reproduction")
socket.create_connection = blocked
socket.socket.connect = blocked
socket.socket.connect_ex = blocked
root, kind, target = sys.argv[1:4]
sys.path.insert(0, root)
sys.argv = [target] + sys.argv[4:]
if kind == "module":
    runpy.run_module(target, run_name="__main__")
else:
    runpy.run_path(target, run_name="__main__")
'''


def verify(root=ROOT):
    count = 0
    for line in (root / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        path = root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Release file changed: {name}')
        count += 1
    print(f'Verified {count} release files.', flush=True)


def compare(expected, actual):
    import pandas as pd
    left, right = pd.read_csv(expected), pd.read_csv(actual)
    pd.testing.assert_frame_equal(left, right, check_dtype=False, rtol=1e-10, atol=1e-8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT / 'build/reproduction')
    args = parser.parse_args()
    verify()
    manifest = json.loads((ROOT / CAMPAIGN / 'manifest.json').read_text())
    for name, expected in manifest.get('external_hashes', {}).items():
        path = ROOT / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Optional dataset checksum mismatch: {name}')
    if args.verify_only:
        return
    output = args.output.resolve()
    if output.exists():
        parser.error(f'Output already exists: {output}. Choose a new --output directory.')
    if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / 'build'):
        parser.error('Output inside the repository must be under build/.')
    if output == ROOT or ROOT.is_relative_to(output):
        parser.error('Output must not contain the source repository.')
    # Copy top-level entries separately so the output cannot recursively include itself.
    output.mkdir(parents=True)
    ignored = shutil.ignore_patterns('.git', '.venv', '__pycache__', '.pytest_cache', '.cache', '*.egg-info')
    for path in ROOT.iterdir():
        if path.name.startswith('.') or path.name in {'build', '__pycache__'} or path.name.endswith('.egg-info'):
            continue
        target = output / path.name
        if path.is_dir():
            shutil.copytree(path, target, ignore=ignored)
        else:
            shutil.copy2(path, target)
    # These are disposable copies, never the archived result tables.
    shutil.rmtree(output / CAMPAIGN / 'results')
    shutil.rmtree(output / AUDIT)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MPLCONFIGDIR=str(output / '.cache/matplotlib'))
    env.pop('PYTHONPATH', None)
    def run(import_root, kind, target, *arguments):
        subprocess.run([sys.executable, '-c', OFFLINE, str(import_root), kind, str(target), *arguments],
                       cwd=output, env=env, check=True)
    run(output, 'module', 'fittsbench', 'analyze', '--figures')
    run(output / 'benchmark', 'script', output / CAMPAIGN / 'runner.py',
        'analyze', '--folder', str(output / CAMPAIGN))
    run(output / 'benchmark', 'script', output / 'scripts/final_audit.py')
    run(output / 'benchmark', 'script', output / 'scripts/build_paper_assets.py')
    run(output, 'script', output / 'scripts/check_report_results.py')
    checked = []
    omitted = []
    for directory in [CAMPAIGN / 'results', AUDIT]:
        for expected in sorted((ROOT / directory).glob('*.csv')):
            name = expected.relative_to(ROOT)
            if expected.name == 'table_optional_touchml_accuracy.csv' and not (output / name).exists():
                omitted.append(str(name))
                continue
            compare(expected, output / name)
            checked.append(str(name))
    import numpy as np
    archived_audit = json.loads((ROOT / AUDIT / 'audit.json').read_text())
    rebuilt_audit = json.loads((output / AUDIT / 'audit.json').read_text())
    for key, expected in archived_audit['optional'].items():
        if key == 'source_sha256':
            continue
        actual = rebuilt_audit['optional'][key]
        if isinstance(expected, (float, int, list)):
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-8)
        else:
            assert actual == expected, key
    status = json.loads((output / CAMPAIGN / 'results/status.json').read_text())
    assert status['complete'] and status['successful_cells'] == status['expected_calls'] == 915
    summary = {'passed': True, 'network_disabled': True, 'successful_cells': 915,
               'csv_tables_compared': checked, 'optional_tables_not_recomputed': omitted,
               'python': sys.version, 'output': str(output)}
    (output / 'reproduction-check.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Reproduced 915 cells; matched {len(checked)} CSV tables. Optional tables omitted: {len(omitted)}.\nOutput: {output}')


if __name__ == '__main__':
    main()
