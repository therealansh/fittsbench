import json
from pathlib import Path

import numpy as np
import pytest

from fittsbench import analysis, campaign
from fittsbench._types import RunSpec
from fittsbench.loaders import mackenzie


def spec():
    return RunSpec('mackenzie', 'time', 'mackenzie_mt', campaign.MODELS[0], 5,
                   (), ('A8W8',), 518, 'v1', 'predict', 1, 4)


@pytest.mark.parametrize('value', [0, -1, True, float('nan'), float('inf')])
def test_invalid_numeric_predictions(value):
    with pytest.raises(ValueError):
        campaign.parse(json.dumps({'predictions': [{'cond_id': 'A8W8', 'time_ms': value}]}), spec())


def test_duplicate_prediction_rejected():
    with pytest.raises(ValueError):
        campaign.parse(json.dumps({'predictions': [{'cond_id': 'A8W8', 'time_ms': 200}] * 2}), spec())


def test_surrounding_prose_does_not_discard_valid_predictions():
    values = campaign.parse('Explanation.\n{"predictions":[{"cond_id":"A8W8","time_ms":200}]}', spec())
    assert values[0].value == 200


def test_single_heldout_cell_remains_scoreable():
    import pandas as pd
    frame = pd.DataFrame([{'cond_id': 'A8W8', 'truth': 200., 'pred': v, 'repeat': r, 'run_id': str(r)}
                          for r, v in enumerate([190., 210., 200.], 1)])
    score = analysis._score_block(frame, mackenzie.load()[1])
    assert score['primary_mae'] == pytest.approx(20 / 3)
    assert np.isnan(score['implied_a']) and np.isnan(score['ci_lo'])


def test_paid_request_cannot_start_without_reservation(tmp_path, monkeypatch):
    s = spec()
    campaign.dump(tmp_path / 'requests.json', [campaign.asdict(s)])
    (tmp_path / 'inputs').mkdir()
    mackenzie.load()[1].to_csv(tmp_path / 'inputs/conditions.csv', index=False)
    manifest = {'routes': {s.model: {'pricing': {'prompt': '1', 'completion': '1'}, 'tag': 'test'}},
                'max_tokens': 8192, 'reasoning': {'effort': 'low'}}
    monkeypatch.setattr(campaign, 'verify', lambda _: manifest)
    calls = []
    def api(path, *args, **kwargs):
        calls.append(path)
        assert path == '/key'
        return {'data': {'limit_remaining': 2.28}}
    monkeypatch.setattr(campaign, 'api', api)
    campaign.run(tmp_path, 22.95)
    assert calls == ['/key']
    assert not list((tmp_path / 'runs').rglob('*.json'))


def test_full_matrix_and_provenance(tmp_path, monkeypatch):
    project = Path(__file__).resolve().parents[2]
    def api(path, *args, **kwargs):
        if path == '/models':
            return {'data': [{'id': m} for m in campaign.MODELS]}
        return {'data': {'endpoints': [{'tag': 'test', 'status': 0,
                                       'pricing': {'prompt': '0', 'completion': '0'}}]}}
    monkeypatch.setattr(campaign, 'api', api)
    manifest = campaign.prepare(tmp_path, project)
    assert manifest['n_requests'] == 1065
    assert manifest['scope']['offgrid'] == 42
    assert manifest['scope']['rq3'] == 9
    specs = [RunSpec(**s) for s in json.loads((tmp_path / 'requests.json').read_text())]
    assert len({s.cell_id for s in specs}) == 1065
    assert all(not set(s.anchor_cond_ids) & set(s.scored_cond_ids) for s in specs)
    assert campaign.verify(tmp_path) == manifest
    import pandas as pd
    from fittsbench._types import RunRecord, Usage
    from fittsbench.bench import _write, record_path
    collected = pd.read_csv(tmp_path / 'inputs/conditions.csv')
    for s in specs:
        if s.dataset != 'collected_trackpad_including' or s.model != campaign.MODELS[0] or s.n_anchors != 5:
            continue
        truth = collected[collected.dataset == s.dataset].set_index('cond_id').time_ms
        raw = json.dumps({'predictions': [{'cond_id': c, 'time_ms': float(truth[c]) + s.repeat}
                                         for c in s.scored_cond_ids]})
        record = RunRecord(s, raw, campaign.parse(raw, s), 'ok', 'fake', s.model, {}, Usage(0, 0, 0), 'test')
        _write(record, record_path(s, tmp_path / 'runs'))
    monkeypatch.setattr(analysis, 'RESULTS', tmp_path / 'results')
    campaign.analyze(tmp_path)
    status = json.loads((tmp_path / 'results/status.json').read_text())
    assert status['successful_cells'] == 6 and not status['complete']
    scores = pd.read_csv(tmp_path / 'results/table_collected_comparison.csv')
    assert (scores.primary_mae == 2).all()
    (tmp_path / 'inputs/collected_conditions.csv').write_text('corrupted')
    with pytest.raises(ValueError, match='Frozen'):
        campaign.verify(tmp_path)


def test_success_is_charged_once_and_reused_on_resume(tmp_path, monkeypatch):
    s = spec()
    campaign.dump(tmp_path / 'requests.json', [campaign.asdict(s)])
    (tmp_path / 'inputs').mkdir()
    mackenzie.load()[1].to_csv(tmp_path / 'inputs/conditions.csv', index=False)
    route = {'pricing': {'prompt': '0.00001', 'completion': '0.00001'}, 'tag': 'test'}
    monkeypatch.setattr(campaign, 'verify', lambda _: {'routes': {s.model: route}, 'max_tokens': 8192,
                                                      'reasoning': {'effort': 'low'}})
    calls = []
    def api(path, *args, **kwargs):
        calls.append(path)
        if path == '/key':
            return {'data': {'limit_remaining': 2.28}}
        return {'choices': [{'message': {'content': '{"predictions":[{"cond_id":"A8W8","time_ms":200}]}'}}],
                'usage': {'cost': 0.01, 'prompt_tokens': 10, 'completion_tokens': 20}, 'model': s.model}
    monkeypatch.setattr(campaign, 'api', api)
    campaign.run(tmp_path, 22.95)
    campaign.run(tmp_path, 22.95)
    assert calls.count('/chat/completions') == 1
    ledger = json.loads((tmp_path / 'spending.json').read_text())
    assert sum(row['charge'] for row in ledger.values()) == pytest.approx(.01)


def test_representation_error_is_per_call_not_ensemble():
    import pandas as pd
    rows = []
    for representation in ('structured', 'natural_language', 'rendered_interface'):
        for repeat, value in enumerate((100., 200., 300.), 1):
            rows.append(dict(protocol_version=4, dataset='pdd', model='test', task='time', n_anchors=0,
                             prompt_version='rq3-v1', representation=representation, cond_id='example',
                             truth=200., pred=value, repeat=repeat, run_id=str(repeat), parse_status='ok'))
    table = analysis.table5_rq3(pd.DataFrame(rows))
    assert table.iloc[0].structured_abs_error_ms == pytest.approx(200 / 3)
    assert table.iloc[0].structured_ensemble_abs_error_ms == 0
