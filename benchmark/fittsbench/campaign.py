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
import sys
import threading
import time
import urllib.error
import urllib.request

import pandas as pd

from fittsbench import analysis, bench, gates, offgrid, prompts
from fittsbench._types import RunRecord, RunSpec, Usage
from fittsbench.llm import extract_provider
from fittsbench.loaders import mackenzie, pdd
from fittsbench.models import id_fitts
from fittsbench.rendering import render_pdd_conditions
from fittsbench.splits import load_splits

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['anthropic/claude-opus-5.5', 'openai/gpt-6.1-sol', 'google/gemini-4-argon',
          'qwen/qwen3.8-flash', 'deepseek/deepseek-v4.1-flash',
          'nvidia/nemotron-3-ultra-550b-a55b:free', 'google/gemma-4-31b-it:free']
VISION = 'openai/gpt-6.1-sol'
ANCHORS = ['A48W8', 'A32W12', 'A48W4', 'A32W4', 'A48W12']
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


def collected_specs(name, frame):
    specs = []
    device, posture = frame.iloc[0][['device', 'posture']]
    context = (f'Browser reciprocal horizontal pointing. Device: {device}. Posture: {posture}. '
               'Dimensions are physical millimetres; target height is 24 mm. '
               'Tap or click alternating targets as quickly and accurately as possible. '
               'Predict the participant-weighted mean recorded pointing-task interval in milliseconds, '
               'including hits and misses. The active target switches after each recorded attempt. '
               'The pooled sample combines collector versions; the revised version adds practice and '
               'requires a correct starting press. Recorded intervals use successive pointerdown handlers; '
               'historical event boundaries are not independently verified. Practice and starting presses '
               'are excluded; recorded interruptions are retained.')
    for k in (0, 1, 3, 5):
        anchors = frame[frame.cond_id.isin(ANCHORS[:k])]
        targets = frame[~frame.cond_id.isin(ANCHORS[:k])]
        geometry = prompts.describe_conditions(targets)
        examples = prompts.describe_anchors(anchors, 'time')
        output = ('Return only JSON: {"predictions":[{"cond_id":"...","time_ms":123.4}]}. '
                  'Include each requested condition exactly once, with a finite positive time.')
        for version in ('v1', 'v2'):
            prompt = (f'{context}\n{examples}\nPredict these conditions:\n{geometry}\n{output}' if version == 'v1'
                      else f'Estimate human intervals for:\n{geometry}\n{context}\n{examples}\n{output}')
            for model in MODELS:
                for repeat in (1, 2, 3):
                    specs.append(RunSpec(name, 'time', 'recorded_pointing_task_interval', model, k,
                                         tuple(ANCHORS[:k]), tuple(targets.cond_id), 518, version,
                                         prompt, repeat, 4))
    return specs


def prepare(folder, project):
    if (folder / 'manifest.json').exists():
        return verify(folder)
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, '-m', 'fittsbench.pooled',
                    '--output', str(folder / 'inputs')], cwd=project,
                   env=dict(os.environ, PYTHONPATH=str(project)), check=True)
    core = {'mackenzie': mackenzie.load()[1], 'pdd': pdd.load()[1]}
    splits = load_splits()
    frames, specs = dict(core), []
    for name, frame in core.items():
        anchors = {int(k): v for k, v in splits['datasets'][name]['anchors'].items()}
        specs += bench.expand(dataset=name, conditions=frame, anchors_by_k={0: [], **anchors},
                              split_seed=518, models=MODELS)
    collected = pd.read_csv(folder / 'inputs/collected_conditions.csv')
    collected['id_fitts'] = id_fitts(collected.distance, collected.width)
    for name, frame in collected.groupby('dataset'):
        frames[name] = frame.reset_index(drop=True)
        specs += collected_specs(name, frames[name])
    specs += bench.expand(dataset='mackenzie', conditions=core['mackenzie'], anchors_by_k={0: []},
                          split_seed=518, models=[VISION], tasks=('error',))
    images = render_pdd_conditions(core['pdd'], folder / 'inputs/images')
    specs += bench.expand_rq3(conditions=core['pdd'], model=VISION, image_paths=images)
    specs += offgrid.expand_specs(MODELS)
    specs = [replace(s, protocol_version=4) for s in specs]
    for name, frame in frames.items():
        frame.to_csv(folder / 'inputs' / f'{name}.csv', index=False)
    dump(folder / 'inputs/splits.json', splits)
    pd.concat(frames.values(), ignore_index=True).to_csv(folder / 'inputs/conditions.csv', index=False)
    dump(folder / 'requests.json', [asdict(s) for s in specs])
    gate = gates.run_all()
    dump(folder / 'inputs/validation.json', gate)
    catalog = {m['id']: m for m in api('/models')['data']}
    routes = {}
    preferred = {'anthropic': 'anthropic', 'openai': 'openai', 'google': 'google',
                 'qwen': 'alibaba', 'deepseek': 'fireworks', 'nvidia': 'nvidia'}
    for model in MODELS:
        if model not in catalog:
            raise ValueError(f'Model unavailable: {model}')
        endpoints = api('/models/' + model + '/endpoints')['data']['endpoints']
        endpoints = [e for e in endpoints if e.get('status', 0) == 0]
        if not endpoints:
            raise ValueError(f'No live endpoint: {model}')
        endpoints.sort(key=lambda e: ('flex' in e.get('tag', '') or 'batch' in e.get('tag', ''),
                                      not e.get('tag', '').startswith(preferred[model.split('/')[0]]),
                                      float(e['pricing']['completion']), e.get('tag', '')))
        chosen = endpoints[0]
        if model.endswith(':free') and any(float(chosen['pricing'].get(k, 0)) for k in ('prompt', 'completion')):
            raise ValueError('Free endpoint is not free')
        routes[model] = {'tag': chosen['tag'], 'pricing': chosen['pricing'],
                         'canonical_slug': catalog[model].get('canonical_slug'),
                         'reasoning': ({'max_tokens': 1024, 'exclude': True} if model.startswith('qwen/')
                                       else {'effort': 'low', 'exclude': True}),
                         'supported_parameters': chosen.get('supported_parameters', [])}
    hashes = {str(p.resolve()): sha(p) for p in (folder / 'inputs').rglob('*') if p.is_file()}
    hashes[str((folder / 'requests.json').resolve())] = sha(folder / 'requests.json')
    for base in (ROOT / 'fittsbench', project / 'fittsbench'):
        hashes.update({str(p.resolve()): sha(p) for p in base.rglob('*.py')})
    for p in (ROOT / 'data').rglob('*'):
        if p.is_file() and p.suffix in ('.csv', '.json', '.pickle', '.sqlite'):
            hashes[str(p.resolve())] = sha(p)
    provenance = json.loads((folder / 'inputs/collected_provenance.json').read_text())
    hashes.update(provenance['sources'])
    manifest = {'created': datetime.now(timezone.utc).isoformat(), 'models': MODELS, 'routes': routes,
                'max_tokens': 8192, 'reasoning': {'effort': 'low', 'exclude': True},
                'n_requests': len(specs), 'hashes': hashes, 'protocol_version': 4,
                'scope': dict(Counter('offgrid' if s.representation == 'offgrid' else
                                     'rq3' if s.representation != 'text' else
                                     'error' if s.task == 'error' else s.dataset for s in specs))}
    dump(folder / 'manifest.json', manifest, exclusive=True)
    return manifest


def verify(folder):
    manifest = json.loads((folder / 'manifest.json').read_text())
    for name, expected in manifest['hashes'].items():
        if sha(ROOT.parent / name) != expected:
            raise ValueError(f'Frozen campaign input changed: {name}')
    return manifest


def parse(raw, spec):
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
        if cid not in wanted or cid in seen or type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('Duplicate, unknown, or non-finite prediction')
        if (spec.task == 'time' and value <= 0) or (spec.task == 'error' and not 0 <= value <= 100):
            raise ValueError('Prediction outside permitted range')
        seen.add(cid)
    if seen != wanted:
        raise ValueError('Missing predictions')
    return bench.parse_response(raw, spec.scored_cond_ids, spec.task)[0]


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
    ceiling = min(budget, spent + key_remaining) if key_remaining is not None else budget
    print(json.dumps({'budget': budget, 'effective_ceiling': ceiling, 'charged_or_reserved': spent,
                      'free_quota': key.get('free_model_daily_requests')}), flush=True)
    pending = []
    existing = defaultdict_records(folder)
    for spec in specs:
        records = existing.get(spec.cell_id, [])
        if any(r['parse_status'] == 'ok' for r in records):
            continue
        attempt = max((r['spec']['attempt'] for r in records), default=0) + 1
        if attempt <= 3:
            pending.append(replace(spec, attempt=attempt))
    if smoke:
        pending = [next(s for s in pending if s.model == model) for model in MODELS
                   if any(s.model == model for s in pending)]
    # Round-robin across models so access failures are detected before spending on one full model.
    pending.sort(key=lambda s: (s.repeat, s.n_anchors, s.prompt_version, s.dataset, MODELS.index(s.model)))
    frames = {n: f for n, f in pd.read_csv(folder / 'inputs/conditions.csv').groupby('dataset')}
    synthetic = offgrid.all_conditions()
    lock, free_lock = threading.Lock(), threading.Lock()
    next_free = [0.0]
    failures = Counter()

    def one(spec):
        nonlocal spent
        route = manifest['routes'][spec.model]
        reserve = reservation(spec, route, manifest['max_tokens'])
        with lock:
            if failures[spec.model] >= 3:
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
                   'max_tokens': manifest['max_tokens'], 'reasoning': route.get('reasoning', manifest['reasoning']),
                   'provider': {'only': [route['tag']], 'allow_fallbacks': False,
                                'max_price': {'prompt': float(route['pricing']['prompt']) * 1e6,
                                              'completion': float(route['pricing']['completion']) * 1e6}}}
        if 'response_format' in route.get('supported_parameters', []):
            request['response_format'] = {'type': 'json_object'}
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
            predictions = parse(raw, spec)
            status = 'ok'
            try:
                json.loads(raw)
            except json.JSONDecodeError:
                note = 'Valid prediction JSON extracted from surrounding text; raw response retained.'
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

    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(one, s) for s in pending]
        counts = Counter(f.result() for f in as_completed(futures))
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
    complete = sum(any(r['parse_status'] == 'ok' for r in records.get(s.cell_id, [])) for s in specs)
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
    parser.add_argument('--project', type=Path)
    parser.add_argument('--budget', type=float, default=22.95)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    folder = args.folder.resolve()
    if args.action == 'prepare':
        if not args.project:
            parser.error('--project is required for prepare')
        print(json.dumps(prepare(folder, args.project.resolve())['scope'], indent=2))
    elif args.action == 'analyze':
        analyze(folder)
    else:
        if not math.isfinite(args.budget) or args.budget <= 0:
            parser.error('Budget must be finite and positive')
        with (folder / 'runner.lock').open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(folder, args.budget, args.smoke)


if __name__ == '__main__':
    main()
