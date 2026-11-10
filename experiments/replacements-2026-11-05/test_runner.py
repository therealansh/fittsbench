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
    return specs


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
    catalog = json.loads((Path(__file__).parent / 'config/replacement-models.json').read_text())

    def api(path, **kwargs):
        if path == '/models':
            return catalog
        model = path.split('/')[-2]
        return json.loads((Path(__file__).parent / 'config' / (model + '-endpoints.json')).read_text())

    monkeypatch.setattr(runner, 'api', api)
    manifest = runner.prepare(tmp_path)
    specs = [runner.RunSpec(**s) for s in json.loads((tmp_path / 'requests.json').read_text())]
    assert len(specs) == len({s.cell_id for s in specs}) == 915
    assert all(sum(s.model == m for s in specs) == 150 for m in runner.REPLACEMENTS)
    assert len(list((tmp_path / 'runs').rglob('*.json'))) == 465
    assert manifest['carried_spend'] == pytest.approx(3.1634284558)
    assert manifest['routes'][runner.REPLACEMENTS[0]]['pricing']['completion'] == '1.2e-06'
    assert runner.verify(tmp_path) == manifest
    from fittsbench import campaign
    campaign.verify(runner.PARENT)


def test_notification_does_not_claim_partial_run_complete():
    module = importlib.util.spec_from_file_location('background', Path(__file__).with_name('background.py'))
    background = importlib.util.module_from_spec(module)
    module.loader.exec_module(background)
    assert 'stopped' in background.completion_message(1, 0, {})
    assert 'remain paused' in background.completion_message(0, 0,
        {'complete': False, 'successful_cells': 465, 'expected_calls': 915})
    assert 'All six models finished' in background.completion_message(0, 0,
        {'complete': True, 'successful_cells': 915, 'expected_calls': 915})
