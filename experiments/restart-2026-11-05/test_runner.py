import importlib.util
import json
from pathlib import Path

import pytest

module = importlib.util.spec_from_file_location('replacement_runner', Path(__file__).with_name('runner.py'))
runner = importlib.util.module_from_spec(module)
module.loader.exec_module(runner)


def setup_run(folder, monkeypatch, ceiling=22.95):
    specs = [runner.RunSpec('mackenzie', 'time', 'mackenzie_mt', model, 5,
                           (), ('A8W8',), 518, 'v1', 'predict', repeat, 4)
             for model in runner.REPLACEMENTS for repeat in (1, 2)]
    runner.dump(folder / 'requests.json', [runner.asdict(s) for s in specs])
    (folder / 'inputs').mkdir()
    runner.mackenzie.load()[1].to_csv(folder / 'inputs/conditions.csv', index=False)
    manifest = {'routes': {m: {'pricing': {'prompt': '0.000001', 'completion': '0.000001'},
                                'tag': 'test'} for m in runner.REPLACEMENTS},
                'max_tokens': 8192, 'reasoning': {'effort': 'none'}, 'cumulative_ceiling': ceiling}
    monkeypatch.setattr(runner, 'verify', lambda _: manifest)
    return specs, manifest


def test_failure_stops_only_that_model_and_stays_paused_on_resume(tmp_path, monkeypatch):
    setup_run(tmp_path, monkeypatch)
    calls = []
    failed_model = runner.REPLACEMENTS[0]

    def api(path, body=None, **kwargs):
        if path == '/key':
            return {'data': {'limit_remaining': 100}}
        calls.append(body['model'])
        text = '' if body['model'] == failed_model else '{"predictions":[{"cond_id":"A8W8","time_ms":200}]}'
        return {'choices': [{'message': {'content': text}}],
                'usage': {'cost': .01}, 'model': body['model']}

    monkeypatch.setattr(runner, 'api', api)
    runner.run(tmp_path, 22.95)
    runner.run(tmp_path, 22.95)
    assert calls.count(failed_model) == 1
    assert all(calls.count(m) == 2 for m in runner.REPLACEMENTS[1:])
    ledger = json.loads((tmp_path / 'spending.json').read_text())
    assert sum(x['charge'] for x in ledger.values()) == pytest.approx(.05)


def test_prior_spending_counts_against_cumulative_ceiling(tmp_path, monkeypatch):
    setup_run(tmp_path, monkeypatch, ceiling=3.16)
    runner.dump(tmp_path / 'spending.json', {'previous': {'charge': 3.16, 'status': 'settled'}})
    calls = []

    def api(path, **kwargs):
        calls.append(path)
        assert path == '/key'
        return {'data': {'limit_remaining': 100}}

    monkeypatch.setattr(runner, 'api', api)
    runner.run(tmp_path, 22.95)
    assert calls == ['/key']
    assert not list((tmp_path / 'runs').rglob('*.json'))


def test_prepare_preserves_old_campaign_and_exact_matrix(tmp_path, monkeypatch):
    def api(path, **kwargs):
        model = path.split('/')[-2]
        return json.loads((Path(__file__).parent / 'config' / (model + '-endpoints.json')).read_text())

    monkeypatch.setattr(runner, 'api', api)
    manifest = runner.prepare(tmp_path)
    specs = [runner.RunSpec(**s) for s in json.loads((tmp_path / 'requests.json').read_text())]
    assert len(specs) == len({s.cell_id for s in specs}) == 915
    assert all(sum(s.model == m for s in specs) == 150 for m in runner.REPLACEMENTS)
    assert len(list((tmp_path / 'runs').rglob('*.json'))) == 526
    assert manifest['carried_spend'] == pytest.approx(3.2722821058)
    assert len(manifest['superseded_run_ids']) == 5
    assert len(manifest['offline_reparsed_run_ids']) == 1
    assert len(manifest['preflight_cells']) == 9
    recovered = [json.loads(p.read_text()) for p in (tmp_path / 'runs').rglob('*.json')
                 if json.loads(p.read_text())['spec']['run_id'] in manifest['offline_reparsed_run_ids']][0]
    assert recovered['parse_status'] == 'ok' and '"id A32W12"' in recovered['raw_text']
    assert recovered['predictions'][0]['cond_id'] == 'A32W12'
    assert manifest['routes'][runner.REPLACEMENTS[0]]['data_collection'] == 'deny'
    assert runner.verify(tmp_path) == manifest
    runner.verify(runner.PARENT)


@pytest.mark.parametrize('rows', [
    [{'cond_id': 'id WRONG', 'time_ms': 200}],
    [{'cond_id': 'id A8W8', 'time_ms': 200}, {'cond_id': 'A8W8', 'time_ms': 220}],
    [{'cond_id': 'id A8W8', 'time_ms': True}],
    [{'cond_id': 'id A8W8', 'time_ms': float('nan')}],
    [],
])
def test_normalization_does_not_weaken_validation(tmp_path, monkeypatch, rows):
    specs, _ = setup_run(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        runner.parse(json.dumps({'predictions': rows}), specs[0])


def test_id_prefix_is_normalized_and_documented(tmp_path, monkeypatch):
    specs, _ = setup_run(tmp_path, monkeypatch)
    notes = []
    predictions = runner.parse('{"predictions":[{"cond_id":"id A8W8","time_ms":200}]}', specs[0], notes)
    assert predictions[0].cond_id == 'A8W8' and predictions[0].value == 200
    assert notes and 'raw response retained' in notes[0]
    schema = runner.response_format(specs[0])['json_schema']['schema']
    assert schema['properties']['predictions']['items']['properties']['cond_id']['enum'] == ['A8W8']


def test_authorized_restart_acknowledges_only_previous_failures(tmp_path, monkeypatch):
    _, manifest = setup_run(tmp_path, monkeypatch)
    calls = []

    def api(path, body=None, **kwargs):
        if path == '/key':
            return {'data': {'limit_remaining': 100}}
        calls.append(body['model'])
        return {'choices': [{'message': {'content': ''}}], 'usage': {'cost': .01}}

    monkeypatch.setattr(runner, 'api', api)
    runner.run(tmp_path, 22.95)
    manifest['acknowledged_failure_run_ids'] = [json.loads(p.read_text())['spec']['run_id']
                                              for p in (tmp_path / 'runs').rglob('*.json')]
    runner.run(tmp_path, 22.95)
    runner.run(tmp_path, 22.95)
    assert len(calls) == 6
    assert len(list((tmp_path / 'runs').rglob('*.json'))) == 6


def test_notification_does_not_claim_partial_run_complete():
    module = importlib.util.spec_from_file_location('background', Path(__file__).with_name('background.py'))
    background = importlib.util.module_from_spec(module)
    module.loader.exec_module(background)
    assert 'stopped' in background.completion_message(1, 0, {})
    assert 'remain paused' in background.completion_message(0, 0,
        {'complete': False, 'successful_cells': 465, 'expected_calls': 915})
    assert 'All six models finished' in background.completion_message(0, 0,
        {'complete': True, 'successful_cells': 915, 'expected_calls': 915})
