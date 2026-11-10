"""Run the approved remainder, analyze locally, and notify without scheduling more work."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
CORE = FOLDER.parents[1] / 'benchmark'
COMMAND = [str(CORE / '.venv/bin/python'), str(FOLDER / 'runner.py')]


def completion_message(run_code, analysis_code, status):
    if run_code or analysis_code:
        return 'Benchmark stopped; check execution.log and analysis.log.'
    if status['complete']:
        return f"All six models finished: {status['successful_cells']} successful cells. Results saved."
    return f"Benchmark stopped at {status['successful_cells']}/{status['expected_calls']} cells. Failed models remain paused."


def main():
    with (FOLDER / 'execution.log').open('a') as log:
        run = subprocess.run(COMMAND + ['run', '--folder', str(FOLDER), '--budget', '22.95'],
                             cwd=CORE, stdout=log, stderr=subprocess.STDOUT)
    with (FOLDER / 'analysis.log').open('w') as log:
        analysis = subprocess.run(COMMAND + ['analyze', '--folder', str(FOLDER)],
                                  cwd=CORE, stdout=log, stderr=subprocess.STDOUT)
    status_path = FOLDER / 'results/status.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    note = completion_message(run.returncode, analysis.returncode, status)
    notification = subprocess.run(
        ['/usr/bin/osascript', '-e',
         'on run argv\ndisplay notification (item 1 of argv) with title "FittsBench" sound name "Glass"\nend run',
         note], capture_output=True, text=True)
    (FOLDER / 'completion.json').write_text(json.dumps({
        'finished_at': datetime.now(timezone.utc).isoformat(), 'run_exit_code': run.returncode,
        'analysis_exit_code': analysis.returncode, 'status': status, 'message': note,
        'notification_exit_code': notification.returncode,
        'notification_error': notification.stderr,
    }, indent=2) + '\n')
    print(note, flush=True)


if __name__ == '__main__':
    main()
