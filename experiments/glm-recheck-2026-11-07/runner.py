"""Resume only GLM, reusing the frozen runner with bounded HTTP 429 retries."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import fcntl
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import shutil
import time
import urllib.error

FOLDER = Path(__file__).resolve().parent
PARENT = FOLDER.parent / 'glm-recheck-2026-11-05'
GLM = 'z-ai/glm-5.3-flash'
module = importlib.util.spec_from_file_location('frozen_restart_runner', FOLDER.parent / 'restart-2026-11-05/runner.py')
base = importlib.util.module_from_spec(module)
module.loader.exec_module(base)
RAW_API = base.api
NEXT_START = 0.0
AUDIT_PATH = FOLDER / 'rate_limits.jsonl'


def retry_delay(headers, payload, attempt):
    delay = 30.0 * 2 ** attempt
    try:
        metadata = json.loads(payload)['error']['metadata']
        if not isinstance(metadata, dict):
            metadata = {}
    except (ValueError, KeyError, TypeError):
        metadata = {}
    provider_headers = metadata.get('headers') or {}
    if not isinstance(provider_headers, dict):
        provider_headers = {}
    for value in (headers.get('Retry-After'), metadata.get('retry_after_seconds'),
                  provider_headers.get('Retry-After')):
        if value is None:
            continue
        try:
            seconds = float(value)
        except (ValueError, TypeError):
            try:
                seconds = parsedate_to_datetime(str(value)).timestamp() - time.time()
            except (ValueError, TypeError, OverflowError):
                continue
        if not math.isnan(seconds):
            delay = max(delay, seconds)
    return delay


def paced_api(path, body=None, authenticated=False):
    global NEXT_START
    if body is None:
        return RAW_API(path, authenticated=authenticated)
    if path != '/chat/completions' or body.get('model') != GLM:
        raise ValueError('This restart permits only GLM completion requests')
    for attempt in range(3):
        wait = max(0, NEXT_START - time.monotonic())
        if wait:
            time.sleep(wait)
        NEXT_START = time.monotonic() + 10
        try:
            return RAW_API(path, body, authenticated=authenticated)
        except urllib.error.HTTPError as error:
            if error.code != 429:
                raise
            payload = error.read()
            delay = retry_delay(error.headers or {}, payload, attempt)
            retry = attempt < 2 and delay <= 60
            event = {'time': datetime.now(timezone.utc).isoformat(), 'model': GLM,
                     'request_sha256': hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest(),
                     'http_status': 429, 'attempt': attempt + 1, 'will_retry': retry,
                     'delay_seconds': delay if math.isfinite(delay) else None,
                     'response': payload.decode(errors='replace')}
            with AUDIT_PATH.open('a') as log:
                log.write(json.dumps(event) + '\n')
            print(json.dumps({k: event[k] for k in ('model', 'http_status', 'attempt', 'will_retry', 'delay_seconds')}), flush=True)
            if not retry:
                raise urllib.error.HTTPError(error.url, error.code, error.reason,
                                             error.headers, io.BytesIO(payload)) from error
            # Do not shorten Retry-After; stop when it exceeds the bounded wait policy.
            NEXT_START = max(NEXT_START, time.monotonic() + delay)


def prepare(folder):
    if (folder / 'manifest.json').exists():
        return base.verify(folder)
    previous = base.verify(PARENT)
    ledger = json.loads((PARENT / 'spending.json').read_text())
    if any(r['status'] == 'reserved' for r in ledger.values()):
        raise ValueError('Previous campaign still has in-flight reservations')
    records = base.defaultdict_records(PARENT)
    specs = [base.RunSpec(**s) for s in json.loads((PARENT / 'requests.json').read_text())]
    pending = [s for s in specs if not any(r['parse_status'] == 'ok' and
               r['spec']['run_id'] not in previous['superseded_run_ids'] for r in records.get(s.cell_id, []))]
    assert pending and all(s.model == GLM for s in pending)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ('inputs', 'runs'):
        shutil.copytree(PARENT / name, folder / name, dirs_exist_ok=True)
    for name in ('requests.json', 'spending.json'):
        shutil.copy2(PARENT / name, folder / name)
    acknowledged = set(previous['acknowledged_failure_run_ids'])
    acknowledged.update(r['spec']['run_id'] for rs in records.values() for r in rs
                        if r['model_id'] == GLM and r['parse_status'] != 'ok')
    hashes = dict(previous['hashes'])
    for name in ('inputs', 'runs'):
        for path in (folder / name).rglob('*'):
            if path.is_file():
                hashes[str(path.resolve())] = base.sha(path)
    for path in (folder / 'requests.json', Path(__file__), folder / 'background.py',
                 PARENT / 'manifest.json', PARENT / 'spending.json'):
        if path.exists():
            hashes[str(path.resolve())] = base.sha(path)
    manifest = dict(previous, created=datetime.now(timezone.utc).isoformat(), hashes=hashes,
                    parent_campaign=str(PARENT), carried_spend=sum(r['charge'] for r in ledger.values()),
                    acknowledged_failure_run_ids=sorted(acknowledged),
                    preflight_cells=[min(pending, key=lambda s: (s.repeat, s.n_anchors, s.prompt_version, s.dataset)).cell_id],
                    rate_limit_policy={'model': GLM, 'min_start_interval_seconds': 10, 'backoff_seconds': [30, 60],
                        'max_http_attempts_per_cell': 3, 'max_retry_wait_seconds': 60,
                        'retry_status_codes': [429]},
                    amendment='User requested a fresh GLM availability check on November 7; run only the next unfinished cell with existing bounded retries.')
    base.dump(folder / 'manifest.json', manifest, exclusive=True)
    return manifest


def main():
    global AUDIT_PATH
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'run', 'analyze'])
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--budget', type=float, default=22.95)
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    folder = args.folder.resolve()
    if args.action == 'prepare':
        print(json.dumps({'carried_spend': prepare(folder)['carried_spend']}))
    elif args.action == 'analyze':
        base.analyze(folder)
    else:
        if not math.isfinite(args.budget) or args.budget <= 0:
            parser.error('Budget must be finite and positive')
        AUDIT_PATH = folder / 'rate_limits.jsonl'
        with ExitStack() as stack:
            for directory in (folder, PARENT, FOLDER.parent / 'glm-final-2026-11-05',
                              FOLDER.parent / 'glm-resume-2026-11-05',
                              FOLDER.parent / 'restart-2026-11-05',
                              FOLDER.parent / 'replacements-2026-11-05',
                              FOLDER.parent / 'rerun-2026-11-05'):
                handle = stack.enter_context((directory / 'runner.lock').open('a'))
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            base.api = paced_api
            base.run(folder, args.budget, smoke=args.probe)


if __name__ == '__main__':
    main()
