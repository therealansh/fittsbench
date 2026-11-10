"""Fresh, isolated benchmark campaigns with durable per-request spending reservations."""

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request

CORE = Path(__file__).resolve().parents[2] / 'benchmark'
sys.path.insert(0, str(CORE))

import pandas as pd

from fittsbench import analysis, bench, gates, offgrid, prompts
from fittsbench._types import RunRecord, RunSpec, Usage
from fittsbench.llm import extract_provider
from fittsbench.loaders import mackenzie, pdd
from fittsbench.models import id_fitts
from fittsbench.rendering import render_pdd_conditions
from fittsbench.splits import load_splits

ROOT = CORE
FOLDER = Path(__file__).resolve().parent
PARENT = FOLDER.parent / 'replacements-2026-11-05'
RETAINED = ['anthropic/claude-opus-5.5', 'openai/gpt-6.1-sol', 'google/gemini-4-argon']
REPLACEMENTS = ['deepseek/deepseek-v4.1-flash-1017', 'z-ai/glm-5.3-flash', 'moonshotai/kimi-k3.1-pro']
MODELS = RETAINED + REPLACEMENTS
BASE = 'https://openrouter.ai/api/v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        with path.open('x') as handle:
            json.dump(value, handle, indent=2, sort_keys=True, default=str)
    else:
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str))
        temporary.replace(path)


def api(path, body=None, authenticated=False):
    headers = {'Content-Type': 'application/json'}
    if authenticated:
        headers['Authorization'] = 'Bearer ' + os.environ['OPENROUTER_API_KEY']
    req = urllib.request.Request(BASE + path, headers=headers,
                                 data=json.dumps(body).encode() if body is not None else None)
    with urllib.request.urlopen(req, timeout=180 if body else 30) as response:
        return json.load(response)


def prepare(folder, project=None):
    if (folder / 'manifest.json').exists():
        return verify(folder)
    previous = verify(PARENT)
    ledger = json.loads((PARENT / 'spending.json').read_text())
    if any(r['status'] == 'reserved' for r in ledger.values()):
        raise ValueError('Previous campaign still has in-flight reservations')
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copytree(PARENT / 'inputs', folder / 'inputs', dirs_exist_ok=True)
    shutil.copy2(PARENT / 'requests.json', folder / 'requests.json')
    specs = [RunSpec(**s) for s in json.loads((folder / 'requests.json').read_text())]
    routes = json.loads(json.dumps(previous['routes']))
    for model in REPLACEMENTS[:2]:
        endpoints = api('/models/' + model + '/endpoints')['data']['endpoints']
        endpoint = next(e for e in endpoints if e['tag'] == 'fireworks' and e.get('status', 0) == 0)
        assert {'reasoning', 'structured_outputs', 'response_format'} <= set(endpoint['supported_parameters'])
        routes[model].update(tag=endpoint['tag'], pricing=endpoint['pricing'],
                             supported_parameters=endpoint['supported_parameters'],
                             strict_schema=True, data_collection='deny',
                             max_tokens=32768 if model.startswith('z-ai/') else 8192)
        dump(folder / 'inputs' / (model.split('/')[-1] + '-restart-endpoint.json'), endpoint)
    superseded, acknowledged, reparsed = [], [], []
    for path in (PARENT / 'runs').rglob('*.json'):
        record = json.loads(path.read_text())
        run_id = record['spec']['run_id']
        if record['model_id'] == REPLACEMENTS[1]:
            superseded.append(run_id)
        if record['parse_status'] != 'ok':
            acknowledged.append(run_id)
        if record['parse_status'] == 'failed' and record['raw_text']:
            notes = []
            spec = RunSpec(**{k: v for k, v in record['spec'].items() if k not in ('cell_id', 'run_id')})
            try:
                predictions = parse(record['raw_text'], spec, notes)
            except (ValueError, KeyError, TypeError):
                pass
            else:
                record['predictions'] = [asdict(p) for p in predictions]
                record['parse_status'] = 'ok'
                record['note'] = 'Offline reparse; no new API request. ' + ' '.join(notes)
                record['model_params']['evaluation_reparse'] = {
                    'source_path': str(path.resolve()), 'source_sha256': sha(path),
                    'previous_parse_status': 'failed'}
                reparsed.append(run_id)
        target = folder / 'runs' / path.relative_to(PARENT / 'runs')
        dump(target, record)
    dump(folder / 'spending.json', ledger)
    records = defaultdict_records(folder)
    pending = [s for s in specs if not any(r['parse_status'] == 'ok' and
               r['spec']['run_id'] not in superseded for r in records.get(s.cell_id, []))]
    preflight = []
    for model in REPLACEMENTS:
        candidates = [s for s in pending if s.model == model]
        for selector in (lambda s: any(r['spec']['run_id'] in acknowledged for r in records.get(s.cell_id, [])),
                         lambda s: s.n_anchors == 5,
                         lambda s: s.representation == 'offgrid'):
            chosen = next((s for s in candidates if selector(s) and s.cell_id not in preflight), None)
            if chosen is None:
                chosen = next((s for s in candidates if s.cell_id not in preflight), None)
            if chosen:
                preflight.append(chosen.cell_id)
    hashes = dict(previous['hashes'])
    for path in (folder / 'inputs').rglob('*'):
        if path.is_file():
            hashes[str(path.resolve())] = sha(path)
    for path in [folder / 'requests.json', Path(__file__), folder / 'background.py',
                 PARENT / 'manifest.json', PARENT / 'spending.json']:
        if path.exists():
            hashes[str(path.resolve())] = sha(path)
    for path in (folder / 'runs').rglob('*.json'):
        hashes[str(path.resolve())] = sha(path)
    manifest = dict(previous, created=datetime.now(timezone.utc).isoformat(), routes=routes,
                    hashes=hashes, parent_campaign=str(PARENT),
                    carried_spend=sum(r['charge'] for r in ledger.values()),
                    acknowledged_failure_run_ids=acknowledged, superseded_run_ids=superseded,
                    offline_reparsed_run_ids=reparsed, preflight_cells=preflight,
                    amendment='User authorized fixes and restart. GLM reruns on one provider; Kimi IDs normalized.')
    dump(folder / 'manifest.json', manifest, exclusive=True)
    return manifest


def verify(folder):
    manifest = json.loads((folder / 'manifest.json').read_text())
    for name, expected in manifest['hashes'].items():
        if sha(CORE.parent / name) != expected:
            raise ValueError(f'Frozen campaign input changed: {name}')
    return manifest


def parse(raw, spec, notes=None):
    match = bench._OBJECT.search(raw)
    if not match:
        raise ValueError('No JSON prediction object')
    entries = json.loads(match.group(0))['predictions']
    if not isinstance(entries, list):
        raise ValueError('Missing predictions list')
    wanted, seen = set(spec.scored_cond_ids), set()
    key = 'time_ms' if spec.task == 'time' else 'error_pct'
    for row in entries:
        cid, value = row['cond_id'], row[key]
        if isinstance(cid, str) and cid.startswith('id ') and cid[3:] in wanted:
            cid = row['cond_id'] = cid[3:]
            if notes is not None and not notes:
                notes.append('Normalized literal id prefix against the exact requested IDs; raw response retained.')
        if cid not in wanted or cid in seen or type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('Duplicate, unknown, or non-finite prediction')
        if (spec.task == 'time' and value <= 0) or (spec.task == 'error' and not 0 <= value <= 100):
            raise ValueError('Prediction outside permitted range')
        seen.add(cid)
    if seen != wanted:
        raise ValueError('Missing predictions')
    return bench.parse_response(json.dumps({'predictions': entries}), spec.scored_cond_ids, spec.task)[0]


def response_format(spec):
    key = 'time_ms' if spec.task == 'time' else 'error_pct'
    return {'type': 'json_schema', 'json_schema': {'name': 'pointing_predictions', 'strict': True,
            'schema': {'type': 'object', 'additionalProperties': False, 'required': ['predictions'],
                       'properties': {'predictions': {'type': 'array',
                           'minItems': len(spec.scored_cond_ids), 'maxItems': len(spec.scored_cond_ids),
                           'items': {'type': 'object', 'additionalProperties': False,
                                    'required': ['cond_id', key], 'properties': {
                                        'cond_id': {'type': 'string', 'enum': list(spec.scored_cond_ids)},
                                        key: {'type': 'number'}}}}}}}}


def reservation(spec, route, max_tokens):
    # UTF-8 byte count conservatively exceeds text tokens; image allowance is per attached image.
    input_bound = len(spec.prompt.encode()) + 1024 + 20000 * len(spec.image_paths)
    price = route['pricing']
    return 1.1 * (input_bound * float(price['prompt']) + max_tokens * float(price['completion'])
                  + float(price.get('request', 0)))


def run(folder, budget, smoke=False):
    manifest = verify(folder)
    specs = [RunSpec(**s) for s in json.loads((folder / 'requests.json').read_text())]
    key = api('/key', authenticated=True)['data']
    ledger_path = folder / 'spending.json'
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    spent = sum(r['charge'] for r in ledger.values())
    key_remaining = key.get('limit_remaining')
    ceiling = min(budget, manifest['cumulative_ceiling'],
                  spent + key_remaining if key_remaining is not None else budget)
    print(json.dumps({'budget': budget, 'effective_ceiling': ceiling, 'charged_or_reserved': spent,
                      'free_quota': key.get('free_model_daily_requests')}), flush=True)
    pending = []
    existing = defaultdict_records(folder)
    for spec in specs:
        records = existing.get(spec.cell_id, [])
        if any(r['parse_status'] == 'ok' and r['spec']['run_id'] not in
               manifest.get('superseded_run_ids', []) for r in records):
            continue
        attempt = max((r['spec']['attempt'] for r in records), default=0) + 1
        if attempt <= 3:
            pending.append(replace(spec, attempt=attempt))
    if smoke:
        pending = [s for s in pending if s.cell_id in manifest['preflight_cells']]
    # Round-robin across models so access failures are detected before spending on one full model.
    pending.sort(key=lambda s: (s.repeat, s.n_anchors, s.prompt_version, s.dataset, MODELS.index(s.model)))
    frames = {n: f for n, f in pd.read_csv(folder / 'inputs/conditions.csv').groupby('dataset')}
    synthetic = offgrid.all_conditions()
    lock, free_lock = threading.Lock(), threading.Lock()
    next_free = [0.0]
    failures = Counter(r['model_id'] for records in existing.values() for r in records
                       if r['parse_status'] != 'ok' and r['spec']['run_id'] not in
                       manifest.get('acknowledged_failure_run_ids', []))

    def one(spec):
        nonlocal spent
        route = manifest['routes'][spec.model]
        max_tokens = route.get('max_tokens', manifest['max_tokens'])
        reserve = reservation(spec, route, max_tokens)
        with lock:
            if failures[spec.model] >= 1:
                return 'model_paused'
            if spent + reserve > ceiling:
                return 'budget_paused'
            if spec.run_id in ledger:
                return 'reserved_pending_reconciliation'
            ledger[spec.run_id] = {'charge': reserve, 'status': 'reserved', 'model': spec.model}
            spent += reserve
            dump(ledger_path, ledger)
        if spec.model.endswith(':free'):
            with free_lock:
                delay = max(0, next_free[0] - time.monotonic())
                if delay:
                    time.sleep(delay)
                next_free[0] = time.monotonic() + 4.1
        content = spec.prompt
        if spec.image_paths:
            content = [{'type': 'text', 'text': spec.prompt}] + [
                {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' +
                    base64.b64encode(Path(p).read_bytes()).decode()}} for p in spec.image_paths]
        request = {'model': spec.model, 'messages': [{'role': 'user', 'content': content}],
                   'max_tokens': max_tokens, 'reasoning': route.get('reasoning', manifest['reasoning']),
                   'provider': {'only': [route['tag']], 'allow_fallbacks': False,
                                'max_price': {'prompt': float(route['pricing']['prompt']) * 1e6,
                                              'completion': float(route['pricing']['completion']) * 1e6}}}
        if route.get('data_collection'):
            request['provider']['data_collection'] = route['data_collection']
        if route.get('strict_schema'):
            request['provider']['require_parameters'] = True
        if 'response_format' in route.get('supported_parameters', []):
            request['response_format'] = response_format(spec) if route.get('strict_schema') else {'type': 'json_object'}
        started = time.monotonic()
        envelope, raw, predictions, note, status, charge = {}, '', (), '', 'error', reserve
        try:
            envelope = api('/chat/completions', request, authenticated=True)
            usage = envelope.get('usage') or {}
            reported_cost = usage.get('cost')
            if reported_cost is not None:
                amount = float(reported_cost)
                if not math.isfinite(amount) or amount < 0:
                    raise ValueError('Invalid API cost')
                charge = amount
            raw = envelope['choices'][0]['message'].get('content') or ''
            status = 'failed'
            parse_notes = []
            predictions = parse(raw, spec, parse_notes)
            note = ' '.join(parse_notes)
            status = 'ok'
            try:
                json.loads(raw)
            except json.JSONDecodeError:
                note += ' Valid prediction JSON extracted from surrounding text; raw response retained.'
        except urllib.error.HTTPError as error:
            charge = 0.0
            note = f'HTTP {error.code}: ' + error.read().decode(errors='replace')[:1000]
        except Exception as error:
            note = f'{type(error).__name__}: {error}'
        elapsed = (time.monotonic() - started) * 1000
        usage = envelope.get('usage') or {}
        record = RunRecord(spec, raw, predictions, status, 'openrouter', spec.model,
                           {'request': request, 'response': envelope, 'served_model': envelope.get('model', ''),
                            'served_provider': extract_provider(envelope), 'budget_charge': charge},
                           Usage(usage.get('prompt_tokens', 0), usage.get('completion_tokens', 0), elapsed),
                           datetime.now(timezone.utc).isoformat(),
                           bench._geometry(synthetic[spec.dataset] if spec.representation == 'offgrid'
                                           else frames[spec.dataset], spec.anchor_cond_ids + spec.scored_cond_ids),
                           bench._time_base_provenance(spec.dataset), note)
        bench._write(record, bench.record_path(spec, folder / 'runs'))
        with lock:
            spent += charge - reserve
            ledger[spec.run_id] = {'charge': charge, 'status': 'settled' if usage.get('cost') is not None
                                  or note.startswith('HTTP ') else 'conservative_reserve', 'model': spec.model}
            dump(ledger_path, ledger)
            if status != 'ok':
                failures[spec.model] += 1
            print(json.dumps({'model': spec.model, 'dataset': spec.dataset, 'k': spec.n_anchors,
                              'repeat': spec.repeat, 'status': status, 'charge': round(charge, 6),
                              'spent_or_reserved': round(spent, 4), 'note': note[:180]}), flush=True)
        return status

    def run_model(model):
        outcomes = Counter()
        for s in pending:
            if s.model != model:
                continue
            outcome = one(s)
            outcomes[outcome] += 1
            if outcome != 'ok':
                break
        return outcomes

    # One in-flight request per model makes first-failure stopping exact.
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(run_model, model) for model in MODELS]
        counts = sum((f.result() for f in as_completed(futures)), Counter())
    print(json.dumps({'outcomes': dict(counts), 'spent_or_reserved': spent}), flush=True)


def defaultdict_records(folder):
    records = {}
    for path in (folder / 'runs').rglob('*.json'):
        record = json.loads(path.read_text())
        records.setdefault(record['spec']['cell_id'], []).append(record)
    return records


def analyze(folder):
    manifest = verify(folder)
    analysis.RESULTS = folder / 'results'
    analysis.RESULTS.mkdir(exist_ok=True)
    frames = {n: f for n, f in pd.read_csv(folder / 'inputs/conditions.csv').groupby('dataset')}
    splits = json.loads((folder / 'inputs/splits.json').read_text())
    pred = analysis.build_predictions(folder / 'runs', frames, protocol_version=4)
    pred = pred[~pred.run_id.isin(manifest.get('superseded_run_ids', []))]
    pred.to_csv(analysis.RESULTS / 'predictions.csv', index=False)
    pd.concat(frames.values()).to_csv(analysis.RESULTS / 'conditions.csv', index=False)
    provenance = {'campaign_manifest': str(folder / 'manifest.json'), 'manifest_sha256': sha(folder / 'manifest.json'),
                  'runs': sorted(pred.run_id.unique()), 'source_hashes': manifest['hashes']}
    tables = {'table1_dataset_validation': analysis.table1_dataset_validation(frames),
              'table_pdd_sensitivity': analysis.table_pdd_sensitivity(),
              'table_split_sensitivity': analysis.table_split_sensitivity(frames, splits),
              'table_optional_offgrid_reference': analysis.table_offgrid_reference(),
              'table6_error_rate': analysis.table6_error_rate(frames, pred)}
    from fittsbench.touchml import DB, summary
    if DB.exists():
        tables['table_optional_touchml_accuracy'] = summary()
    if not pred.empty:
        tables.update(table2_rq1_zero_shot=analysis.table2_rq1(pred, frames),
                      table3_rq2_calibration=analysis.table3_rq2(pred, frames, splits),
                      table4_equal_id=analysis.table4_equal_id(pred, frames),
                      table5_rq3_representation=analysis.table5_rq3(pred),
                      table7_failures=analysis.table7_failures(pred),
                      table8_routing=analysis.table8_routing(pred),
                      table_optional_offgrid_scores=analysis.table_offgrid_scores(pred))
        t3 = tables['table3_rq2_calibration']
        if not t3.empty:
            collected = t3[t3.dataset.str.startswith('collected_')].copy()
            collected['variant'] = collected.dataset.str.rsplit('_', n=1).str[-1]
            collected['device'] = collected.dataset.str.split('_').str[1]
            tables['table_collected_comparison'] = collected
    for name, frame in tables.items():
        analysis.write_table(name, frame, provenance)
    for name in frames:
        analysis.figure1_time_vs_id(frames, pred, name, f'figure1_{name}')
    analysis.figure6_error_rate(tables['table6_error_rate'])
    analysis.figure_offgrid_reference(tables['table_optional_offgrid_reference'])
    if 'table_optional_touchml_accuracy' in tables:
        analysis.figure_touchml_accuracy(tables['table_optional_touchml_accuracy'])
    for table, function in [('table3_rq2_calibration', analysis.figure3_calibration_curve),
                            ('table4_equal_id', analysis.figure4_equal_id),
                            ('table5_rq3_representation', analysis.figure5_representation)]:
        if table in tables and not tables[table].empty:
            function(tables[table])
    records = defaultdict_records(folder)
    specs = [RunSpec(**s) for s in json.loads((folder / 'requests.json').read_text())]
    complete = sum(any(r['parse_status'] == 'ok' and r['spec']['run_id'] not in
                       manifest.get('superseded_run_ids', []) for r in records.get(s.cell_id, [])) for s in specs)
    ledger = json.loads((folder / 'spending.json').read_text()) if (folder / 'spending.json').exists() else {}
    status = {'expected_calls': len(specs), 'successful_cells': complete, 'remaining_cells': len(specs) - complete,
              'spent_or_reserved': sum(x['charge'] for x in ledger.values()),
              'scope': manifest['scope'], 'complete': complete == len(specs)}
    dump(analysis.RESULTS / 'status.json', status)
    (analysis.RESULTS / 'README.md').write_text(
        '# Fresh benchmark campaign\n\n' + f"Completed {complete}/{len(specs)} requested cells.\n\n" +
        'Primary MAE averages per-call absolute errors. Only complete three-repeat configurations are scored.\n'
        'Collected sessions are pooled within device with equal participant weighting; mixed postures remain in provenance and prompts.\n'
        'Including/excluding variants differ only by P-1GJN7I; repeated predictions can also vary.\n'
        'With five anchors, collected data has one held-out condition; slope, correlation and bootstrap interval are undefined.\n'
        'Off-grid values are fit proxies, not human observations. TouchML is spatial accuracy only.\n')
    print(json.dumps(status, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'run', 'analyze'])
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--budget', type=float, default=22.95)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    folder = args.folder.resolve()
    if args.action == 'prepare':
        print(json.dumps(prepare(folder)['scope'], indent=2))
    elif args.action == 'analyze':
        analyze(folder)
    else:
        if not math.isfinite(args.budget) or args.budget <= 0:
            parser.error('Budget must be finite and positive')
        with (folder / 'runner.lock').open('a') as handle, (PARENT / 'runner.lock').open('a') as parent_lock, \
                (FOLDER.parent / 'rerun-2026-11-05/runner.lock').open('a') as original_lock:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(parent_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(original_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(folder, args.budget, args.smoke)


if __name__ == '__main__':
    main()
