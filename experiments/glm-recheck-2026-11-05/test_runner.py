import importlib.util
import io
import json
from pathlib import Path
import urllib.error

import pytest

module = importlib.util.spec_from_file_location('glm_resume', Path(__file__).with_name('runner.py'))
runner = importlib.util.module_from_spec(module)
module.loader.exec_module(runner)


@pytest.fixture
def clock(tmp_path, monkeypatch):
    state = {'now': 100., 'sleeps': []}

    def sleep(seconds):
        state['sleeps'].append(seconds)
        state['now'] += seconds

    monkeypatch.setattr(runner.time, 'monotonic', lambda: state['now'])
    monkeypatch.setattr(runner.time, 'time', lambda: 1000.)
    monkeypatch.setattr(runner.time, 'sleep', sleep)
    monkeypatch.setattr(runner, 'NEXT_START', 0.)
    monkeypatch.setattr(runner, 'AUDIT_PATH', tmp_path / 'rate_limits.jsonl')
    return state


def limited(code=429, wait='7'):
    return urllib.error.HTTPError('https://example.test', code, 'error',
                                 {'Retry-After': wait}, io.BytesIO(b'{"error":{"message":"rate limit"}}'))


def test_retry_after_then_success_charges_only_once(tmp_path, monkeypatch, clock):
    spec = runner.base.RunSpec('mackenzie', 'time', 'mackenzie_mt', runner.GLM, 5,
                              (), ('A8W8',), 518, 'v1', 'predict', 1, 4)
    runner.base.dump(tmp_path / 'requests.json', [runner.base.asdict(spec)])
    runner.base.dump(tmp_path / 'spending.json', {'previous': {'charge': 1., 'status': 'settled'}})
    (tmp_path / 'inputs').mkdir()
    runner.base.mackenzie.load()[1].to_csv(tmp_path / 'inputs/conditions.csv', index=False)
    manifest = {'routes': {runner.GLM: {'pricing': {'prompt': '0.000001', 'completion': '0.000001'}, 'tag': 'test'}},
                'max_tokens': 8192, 'reasoning': {'effort': 'low'}, 'cumulative_ceiling': 1.02}
    monkeypatch.setattr(runner.base, 'verify', lambda _: manifest)
    calls = []

    def api(path, body=None, **kwargs):
        if path == '/key':
            return {'data': {'limit_remaining': 100}}
        calls.append(body)
        if len(calls) <= 2:
            raise limited()
        return {'choices': [{'message': {'content': '{"predictions":[{"cond_id":"A8W8","time_ms":200}]}'}}],
                'usage': {'cost': .01}}

    monkeypatch.setattr(runner, 'RAW_API', api)
    monkeypatch.setattr(runner.base, 'api', runner.paced_api)
    runner.base.run(tmp_path, 22.95)
    runner.base.run(tmp_path, 22.95)
    assert len(calls) == 3 and clock['sleeps'] == [30., 60.]
    ledger = json.loads((tmp_path / 'spending.json').read_text())
    assert len(ledger) == 2 and sum(x['charge'] for x in ledger.values()) == pytest.approx(1.01)
    assert len(runner.AUDIT_PATH.read_text().splitlines()) == 2


@pytest.mark.parametrize('code,wait,expected', [(429, '5', 3), (429, '120', 1), (500, '5', 1)])
def test_retries_are_bounded_and_other_errors_are_not_retried(monkeypatch, clock, code, wait, expected):
    calls = []

    def api(*args, **kwargs):
        calls.append(1)
        raise limited(code, wait)

    monkeypatch.setattr(runner, 'RAW_API', api)
    with pytest.raises(urllib.error.HTTPError) as caught:
        runner.paced_api('/chat/completions', {'model': runner.GLM})
    assert len(calls) == expected
    assert b'rate limit' in caught.value.read()


def test_pacing_and_retry_after_formats(monkeypatch, clock):
    monkeypatch.setattr(runner, 'RAW_API', lambda *args, **kwargs: {})
    runner.paced_api('/chat/completions', {'model': runner.GLM})
    runner.paced_api('/chat/completions', {'model': runner.GLM})
    assert clock['sleeps'] == [10.]
    assert runner.retry_delay({}, b'{"error":{"metadata":{"retry_after_seconds":18}}}', 0) == 30
    assert runner.retry_delay({'Retry-After': 'Thu, 01 Jan 1970 00:17:00 GMT'}, b'{}', 0) == 30
    with pytest.raises(ValueError, match='only GLM'):
        runner.paced_api('/chat/completions', {'model': 'another/model'})


def test_prepare_preserves_854_successes_and_cumulative_spending(tmp_path):
    manifest = runner.prepare(tmp_path)
    records = runner.base.defaultdict_records(tmp_path)
    successes = sum(any(r['parse_status'] == 'ok' and r['spec']['run_id'] not in manifest['superseded_run_ids']
                        for r in rs) for rs in records.values())
    assert successes == 854
    assert manifest['carried_spend'] == pytest.approx(3.5136449098)
    assert manifest['cumulative_ceiling'] == pytest.approx(17.2810980104)
    assert len(manifest['preflight_cells']) == 1
    assert runner.base.verify(tmp_path) == manifest
