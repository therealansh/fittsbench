"""Finalize the existing run without starting or retrying any API requests."""
import fcntl
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
CORE = FOLDER.parents[1] / 'benchmark'


def message(returncode, counts):
    if returncode:
        return 'Run stopped; results processing needs attention. Check analysis.log.'
    return f"Run finished: {sum(counts.values())} successful cells. Results saved; deferred models remain paused."


def main():
    # Holding the runner lock prevents a new paid run while results are generated.
    with (FOLDER / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with (FOLDER / 'analysis.log').open('w') as log:
            result = subprocess.run(
                [str(CORE / '.venv/bin/python'), '-m', 'fittsbench.campaign',
                 'analyze', '--folder', str(FOLDER)], cwd=CORE, stdout=log,
                stderr=subprocess.STDOUT)
        cells = {}
        for path in (FOLDER / 'runs').rglob('*.json'):
            record = json.loads(path.read_text())
            if record['parse_status'] == 'ok':
                cells[record['spec']['cell_id']] = record['model_id']
        counts = Counter(cells.values())
        note = message(result.returncode, counts)
        notification = subprocess.run(
            ['/usr/bin/osascript', '-e',
             'on run argv\ndisplay notification (item 1 of argv) with title "FittsBench" sound name "Glass"\nend run',
             note], capture_output=True, text=True)
        (FOLDER / 'completion.json').write_text(json.dumps({
            'finished_at': datetime.now(timezone.utc).isoformat(),
            'analysis_exit_code': result.returncode,
            'successful_cells_by_model': counts,
            'message': note,
            'notification_exit_code': notification.returncode,
            'notification_error': notification.stderr,
        }, indent=2) + '\n')
        print(note, flush=True)


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        assert CORE.joinpath('fittsbench/campaign.py').is_file()
        assert '3 successful cells' in message(0, {'a': 2, 'b': 1})
        assert 'needs attention' in message(1, {})
        print('Background finalizer checks passed.')
    else:
        main()
