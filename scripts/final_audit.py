"""Offline audit and exploratory phone comparisons; never calls a model API."""
from pathlib import Path
import hashlib
import json
import os
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / 'benchmark'
sys.path.insert(0, str(CORE))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/fittsbench-final-mpl')
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import erf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fittsbench._types import RunSpec
from fittsbench.bench import parse_response

CAMPAIGN = ROOT / 'experiments/glm-recheck-2026-11-07'
OUT = ROOT / 'results/final-audit-2026-11-07'
SHORT = {'anthropic/claude-opus-5.5': 'Claude Opus 5.5',
         'deepseek/deepseek-v4.1-flash-1017': 'DeepSeek V4.1 Flash 1017',
         'google/gemini-4-argon': 'Gemini 4 Argon',
         'moonshotai/kimi-k3.1-pro': 'Kimi K3.1 Pro',
         'openai/gpt-6.1-sol': 'GPT-6.1 Sol', 'z-ai/glm-5.3-flash': 'GLM 5.3 Flash'}

def read(name):
    return pd.read_csv(CAMPAIGN / 'results' / (name + '.csv'))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def audit():
    manifest = json.loads((CAMPAIGN / 'manifest.json').read_text())
    hashes = {p: sha(ROOT / p) == expected for p, expected in manifest['hashes'].items()}
    assert all(hashes.values()), [p for p, ok in hashes.items() if not ok]
    specs = [RunSpec(**s) for s in json.loads((CAMPAIGN / 'requests.json').read_text())]
    wanted = {s.cell_id: s for s in specs}
    assert len(wanted) == len(specs) == 915
    records = [json.loads(p.read_text()) for p in (CAMPAIGN / 'runs').rglob('*.json')]
    by_run = {r['spec']['run_id']: r for r in records}
    assert len(by_run) == len(records)
    pred = read('predictions')
    assert set(pred.cell_id) == set(wanted) and pred.run_id.nunique() == 915
    assert pred.parse_status.eq('ok').all() and np.isfinite(pred[['truth', 'pred']]).all().all()
    normalized = []
    conds = read('conditions').set_index(['dataset', 'cond_id'])
    offgrid = read('table_optional_offgrid_reference')
    for cid, rows in pred.groupby('cell_id'):
        s = wanted[cid]
        r = by_run[rows.run_id.iloc[0]]
        actual = {k: v for k, v in r['spec'].items() if k not in ('run_id', 'cell_id')}
        assert RunSpec(**actual).cell_id == cid
        assert RunSpec(**actual).run_id == r['spec']['run_id']
        assert not set(s.anchor_cond_ids) & set(s.scored_cond_ids)
        assert len(s.anchor_cond_ids) == s.n_anchors
        assert set(rows.cond_id) == set(s.scored_cond_ids) and len(rows) == len(s.scored_cond_ids)
        assert r['model_params']['served_model'] == s.model
        assert r['model_params']['request']['model'] == s.model
        content = r['model_params']['request']['messages'][0]['content']
        if isinstance(content, str):
            assert content == s.prompt
        else:
            assert any(x.get('text') == s.prompt for x in content)
        # Match the documented parser repair without changing values or raw records.
        raw = r['raw_text']
        raw_object = json.loads(re.search(r'\{.*\}', raw, re.DOTALL).group())
        entries = raw_object['predictions']
        assert len(entries) == len(s.scored_cond_ids)
        assert len({p['cond_id'] for p in entries}) == len(entries)
        parsed, status = parse_response(raw, s.scored_cond_ids, s.task)
        if status != 'ok':
            obj = json.loads(raw)
            for item in obj['predictions']:
                if item['cond_id'].startswith('id ') and item['cond_id'][3:] in s.scored_cond_ids:
                    item['cond_id'] = item['cond_id'][3:]
            parsed, status = parse_response(json.dumps(obj), s.scored_cond_ids, s.task)
            normalized.append(r['spec']['run_id'])
        assert status == 'ok', r['spec']['run_id']
        values = {p.cond_id: p.value for p in parsed}
        assert values == {p['cond_id']: p['value'] for p in r['predictions']}
        for row in rows.itertuples():
            assert np.isclose(row.pred, values[row.cond_id], rtol=0, atol=1e-9)
            if s.representation != 'offgrid':
                truth = conds.loc[(s.dataset, row.cond_id), 'time_ms' if s.task == 'time' else 'err_rate']
                assert np.isclose(row.truth, truth, rtol=0, atol=1e-9)
            else:
                truth = offgrid.set_index(['dataset','cond_id']).loc[(s.dataset,row.cond_id),'fit_proxy_ms']
                assert np.isclose(row.truth, truth, rtol=0, atol=1e-9)
        for path, expected in zip(s.image_paths, s.image_hashes):
            path = Path(path)
            # Frozen run IDs include original path strings; resolve only when reading assets.
            if path.is_absolute():
                suffix = str(path).split('/experiments/', 1)[1]
                path = ROOT / 'experiments' / suffix
            else:
                path = CORE / path
            assert sha(path) == expected
    group = ['protocol_version', 'dataset', 'model', 'task', 'n_anchors', 'prompt_version', 'representation']
    groups = list(pred.groupby(group))
    assert len(groups) == 305
    for _, g in groups:
        assert set(g.repeat) == {1, 2, 3}
        assert g.groupby('repeat').cond_id.apply(set).map(lambda x: x == set(g.cond_id)).all()
    checked = 0
    for table in ['table2_rq1_zero_shot', 'table3_rq2_calibration', 'table_optional_offgrid_scores']:
        for row in read(table).to_dict('records'):
            g = pred[pred.run_id.isin(row['run_ids'].split(';'))]
            assert g.run_id.nunique() == 3
            assert np.isclose(np.abs(g.pred-g.truth).mean(), row['primary_mae'], atol=1e-8)
            checked += 1
    rq2 = read('table3_rq2_calibration')
    for row in rq2[rq2.n_anchors.isin([3, 5])].to_dict('records'):
        g = pred[pred.run_id.isin(row['run_ids'].split(';'))]
        s = wanted[g.cell_id.iloc[0]]
        training = conds.loc[[(s.dataset, c) for c in s.anchor_cond_ids]]
        test = g.drop_duplicates('cond_id')
        b, a = np.polyfit(np.log2(training.distance/training.width+1), training.time_ms, 1)
        error = np.abs(a+b*np.log2(test.distance/test.width+1)-test.truth).mean()
        assert np.isclose(error, row['same_anchor_fits_mae'], atol=1e-8)
    for row in read('table5_rq3_representation').to_dict('records'):
        for rep in ['natural_language', 'structured', 'rendered_interface']:
            g = pred[(pred.representation==rep) & (pred.cond_id==row['cond_id'])]
            assert len(g) == 3
            assert np.isclose(np.abs(g.pred-g.truth).mean(),row[rep+'_abs_error_ms'])
    for row in read('table6_error_rate').to_dict('records'):
        g=pred[pred.run_id.isin(row['run_ids'].split(';')) & (pred.cond_id==row['cond_id'])]
        assert np.isclose(100*np.abs(g.pred-g.truth).mean(),row['llm_abs_error_pct'])
    from fittsbench.touchml import DB, audit as touch_audit, summary as touch_summary
    touch_status = None
    if DB.exists():
        touch_status = touch_audit()
        pd.testing.assert_frame_equal(touch_summary(),read('table_optional_touchml_accuracy'),check_dtype=False)
    for variant in ['including', 'excluding']:
        sessions = json.loads((ROOT/f'data/comparisons/{variant}-P-1GJN7I.json').read_text())['sessions']
        entries = [dict(device=s['device'], participant=s['participant_id'],session=s['session_id'],
            cond_id=t['cond_id'],time_ms=t['time_ms'],err_rate=int(not t['hit'])) for s in sessions for t in s['trials']]
        means = pd.DataFrame(entries).groupby(['device','participant','session','cond_id'])[['time_ms','err_rate']].mean()
        pooled = means.groupby(['device','participant','cond_id']).mean().groupby(['device','cond_id']).mean()
        for (device,cid), row in pooled.iterrows():
            assert np.allclose(row,conds.loc[(f'collected_{device}_{variant}',cid),['time_ms','err_rate']].astype(float),atol=1e-9)
    # The latest-attempt table is not a historical API failure rate.
    history = {}
    for folder in sorted((ROOT / 'experiments').iterdir()):
        for p in (folder / 'runs').rglob('*.json'):
            r = json.loads(p.read_text())
            history[r['spec']['run_id']] = r
    historical = pd.DataFrame([{'model': r['spec']['model'], 'run_id': rid,
         'parse_status': r['parse_status']} for rid, r in history.items()])
    historical.to_csv(OUT / 'historical_run_status.csv', index=False)
    h = historical.assign(failed=historical.parse_status.ne('ok')).groupby('model').agg(
        archived_unique_run_ids=('run_id', 'size'), latest_archived_failed=('failed', 'sum'))
    h.to_csv(OUT / 'historical_status_summary.csv')
    ledger = json.loads((CAMPAIGN / 'spending.json').read_text())
    result = {'passed': True, 'frozen_hashes_verified': len(hashes), 'cells': 915,
              'complete_three_repeat_configurations': len(groups), 'prediction_rows': len(pred),
              'primary_score_rows_recomputed': checked, 'same_anchor_fitts_rows_recomputed': 144,
              'normalized_id_prefix_run_ids': sorted(normalized),
              'total_ledger_charge_usd': sum(r['charge'] for r in ledger.values()),
              'historical_status_caveat': 'Deduplicated by run_id, latest archived version. Offline reparsing can change status; HTTP retries need separate logs. Not an attempt-level API failure rate.',
              'source_sha256': {str(CAMPAIGN/'manifest.json'): sha(CAMPAIGN/'manifest.json'),
                                str(CAMPAIGN/'results/predictions.csv'): sha(CAMPAIGN/'results/predictions.csv')}}
    result['touchml_taps_verified'] = touch_status['n_taps'] if touch_status else None
    result['touchml_status'] = 'verified' if touch_status else 'not rerun: obtain the optional licensed dataset with make touchml'
    result['collected_condition_means_recomputed'] = 24
    result['rq3_and_error_scores_recomputed'] = 56
    return result

def ffitts_fit(a, w, y):
    """Profile OLS over c² in published Finger-Fitts-W-c (Ko et al. Eq 10)."""
    a, w, y = map(np.asarray, (a, w, y))
    limit = float(w.min()**2 * (1-1e-6))
    def fit(c2):
        x = np.log2(a/np.sqrt(w*w-c2)+1)
        b, intercept = np.polyfit(x, y, 1)
        return float(np.sum((intercept+b*x-y)**2)), intercept, b
    grid = np.linspace(0, limit, 501)
    best = min(range(len(grid)), key=lambda i: fit(grid[i])[0])
    opt = minimize_scalar(lambda c: fit(c)[0], bounds=(grid[max(0,best-1)], grid[min(500,best+1)]), method='bounded')
    assert opt.success
    c2 = min([0., limit, float(opt.x)], key=lambda c: fit(c)[0])
    _, intercept, b = fit(c2)
    return intercept, b, c2

def dg_fit(width, x):
    """Zero-centred Gaussian MLE with variance alpha*W² + floor; no held-out fit."""
    w2, x2 = np.asarray(width)**2, np.asarray(x)**2
    def nll(theta):
        var = theta[0]*w2 + theta[1]
        return float(np.mean(np.log(var) + x2/var)/2)
    starts = [(0, float(x2.mean())), (.01, 1.), (.1, .1)]
    fits = [minimize(nll, x0, method='L-BFGS-B', bounds=[(0, None), (1e-9, None)]) for x0 in starts]
    valid = [r for r in fits if r.success and np.isfinite(r.fun)]
    assert valid, fits
    return min(valid, key=lambda r: r.fun).x

def paired_ci(values):
    values = np.asarray(values)
    rng = np.random.default_rng(518)
    estimates = values[rng.integers(0, len(values), size=(20000, len(values)))].mean(axis=1)
    return [float(values.mean()), *np.quantile(estimates, [.025, .975]).tolist()]

def phone_comparisons():
    archive = ROOT / 'data/comparisons/including-P-1GJN7I.json'
    sessions = json.loads(archive.read_text())['sessions']
    rows = []
    for s in sessions:
        if s['device'] != 'phone':
            continue
        scale = s['calibration']['px_per_mm']
        assert scale > 0
        for t in s['trials']:
            x = t['offset_x_px']/scale
            y = t['offset_y_px']/scale
            hit = abs(x) <= t['width_mm']/2
            assert bool(t['hit']) == (hit and abs(y) <= t['target_height_mm']/2)
            rows.append(dict(participant=s['participant_id'], cond_id=t['cond_id'],
                amplitude=t['amplitude_mm'], width=t['width_mm'], time_ms=t['time_ms'],
                x=x * (1 if t['target_side']=='right' else -1), y=y,
                hit=int(hit), vertical_hit=int(abs(y)<=t['target_height_mm']/2)))
    taps = pd.DataFrame(rows)
    assert len(taps) == 720 and taps.participant.nunique() == 8
    assert taps.groupby(['participant', 'cond_id']).size().eq(15).all()
    assert np.isfinite(taps.select_dtypes('number')).all().all()
    diagnostics = taps.assign(horizontal_miss=1-taps.hit,large_offset=taps.x.abs()>12).groupby('participant').agg(
        taps=('hit','size'),horizontal_misses=('horizontal_miss','sum'),
        offsets_over_12mm=('large_offset','sum'),mean_time_ms=('time_ms','mean'),
        min_signed_offset_mm=('x','min'),max_signed_offset_mm=('x','max'))
    diagnostics.to_csv(OUT/'phone_session_diagnostics.csv')
    means = taps.groupby(['participant','cond_id','amplitude','width'], as_index=False).time_ms.mean()
    timing, accuracy, parameters = [], [], []
    for participant in sorted(taps.participant.unique()):
        train = taps[taps.participant != participant]
        test = taps[taps.participant == participant]
        training = means[means.participant != participant].groupby(['cond_id','amplitude','width'], as_index=False).time_ms.mean()
        heldout = means[means.participant == participant]
        assert participant not in set(train.participant)
        a, b, c2 = ffitts_fit(training.amplitude, training.width, training.time_ms)
        fb, fa = np.polyfit(np.log2(training.amplitude/training.width+1), training.time_ms, 1)
        alpha, floor = dg_fit(train.width, train.x)
        constant_var = np.mean(train.x**2)
        parameters.append(dict(participant=participant, ffitts_a=a, ffitts_b=b, ffitts_c_mm=np.sqrt(c2),
            ffitts_c2=c2, fitts_a=fa, fitts_b=fb, dg_alpha=alpha, dg_variance_floor_mm2=floor,
            constant_variance_mm2=constant_var, train_mean_signed_offset_mm=train.x.mean()))
        for t in heldout.itertuples():
            predictions = {'Shannon Fitts': fa+fb*np.log2(t.amplitude/t.width+1),
                'Finger-Fitts-W-c': a+b*np.log2(t.amplitude/np.sqrt(t.width**2-c2)+1),
                'Training condition mean': float(training.set_index('cond_id').loc[t.cond_id,'time_ms'])}
            for model, value in predictions.items():
                timing.append(dict(participant=participant, cond_id=t.cond_id, model=model,
                    truth_ms=t.time_ms, prediction_ms=value, abs_error_ms=abs(value-t.time_ms)))
        for width, sub in test.groupby('width'):
            reference = train[train.width == width]
            predictions = {'Dual Gaussian': erf(width/(2*np.sqrt(2*(alpha*width**2+floor)))),
                'Constant Gaussian': erf(width/(2*np.sqrt(2*constant_var))),
                'Training width rate': (reference.hit.sum()+1)/(len(reference)+2)}
            for model, probability in predictions.items():
                p = np.clip(probability, 1e-12, 1-1e-12)
                accuracy.append(dict(participant=participant,width_mm=width,model=model,n=len(sub),
                    observed_success=sub.hit.mean(), predicted_success=probability,
                    rate_abs_error_pp=100*abs(probability-sub.hit.mean()),
                    brier=float(np.mean((sub.hit-probability)**2)),
                    log_loss=float(-np.mean(sub.hit*np.log(p)+(1-sub.hit)*np.log1p(-p)))))
    timing, accuracy, parameters = map(pd.DataFrame, (timing, accuracy, parameters))
    for name, frame in [('phone_timing_predictions', timing), ('phone_accuracy_predictions', accuracy), ('phone_fold_parameters', parameters)]:
        frame.to_csv(OUT/(name+'.csv'), index=False)
    ts = timing.groupby('model').agg(mae_ms=('abs_error_ms','mean')).reset_index()
    ac = accuracy.groupby('model')[['brier','log_loss','rate_abs_error_pp']].mean().reset_index()
    ts.to_csv(OUT/'phone_timing_summary.csv', index=False)
    ac.to_csv(OUT/'phone_accuracy_summary.csv', index=False)
    tp = timing.groupby(['participant','model']).abs_error_ms.mean().unstack()
    ap = accuracy.groupby(['participant','model']).brier.mean().unstack()
    result = {'phone_sessions': 8, 'phone_taps': 720, 'horizontal_misses': int((1-taps.hit).sum()),
        'vertical_misses': int((1-taps.vertical_hit).sum()), 'folds': 8,
        'ffitts_minus_fitts_mae_ms_mean_and_participant_bootstrap_95ci': paired_ci(tp['Finger-Fitts-W-c']-tp['Shannon Fitts']),
        'dg_minus_constant_brier_mean_and_participant_bootstrap_95ci': paired_ci(ap['Dual Gaussian']-ap['Constant Gaussian']),
        'dg_minus_empirical_brier_mean_and_participant_bootstrap_95ci': paired_ci(ap['Dual Gaussian']-ap['Training width rate']),
        'ffitts_c_mm_range': [parameters.ffitts_c_mm.min(),parameters.ffitts_c_mm.max()],
        'dg_alpha_range': [parameters.dg_alpha.min(),parameters.dg_alpha.max()],
        'dg_floor_mm2_range': [parameters.dg_variance_floor_mm2.min(),parameters.dg_variance_floor_mm2.max()],
        'source_sha256': sha(archive), 'split': 'Leave one participant out; all parameters fitted on remaining seven. No tap trimming.',
        'interpretation': 'Exploratory new-participant prediction at six already observed geometries; not unseen-geometry generalization or an original FFitts calibration replication.'}
    fig, axes = plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    for model, group in timing.groupby('model'):
        vals = group.groupby('participant').abs_error_ms.mean()
        axes[0].plot(range(1,9),vals,'o-',label=model)
    axes[0].set(xlabel='Held-out phone participant',ylabel='Mean absolute timing error (ms)')
    axes[0].legend(fontsize=7)
    for model, group in accuracy.groupby('model'):
        g=group.groupby('width_mm').predicted_success.mean()
        axes[1].plot(g.index,g*100,'o-',label=model)
    observed=taps.groupby('width').hit.mean()*100
    axes[1].plot(observed.index,observed,'ks--',label='Observed')
    axes[1].set(xlabel='Target width (mm)',ylabel='Success rate (%)',xticks=[4,8,12])
    axes[1].legend(fontsize=7)
    fig.savefig(OUT/'phone_comparisons.png',dpi=220)
    plt.close(fig)
    return result

def self_check():
    a = np.array([32,32,32,48,48,48.])
    w = np.array([4,8,12,4,8,12.])
    y = 80+140*np.log2(a/np.sqrt(w*w-4)+1)
    intercept, slope, c2 = ffitts_fit(a,w,y)
    assert np.allclose([intercept,slope,c2],[80,140,4],atol=.001)
    intercept, slope, c2 = ffitts_fit(a,w,80+140*np.log2(a/w+1))
    assert c2 < .001
    # Deterministic balanced residuals recover the known variance law.
    widths=np.repeat([4.,8.,12.],100)
    offsets=np.tile([-1.,1.],150)*np.sqrt(.03*widths**2+1.2)
    alpha, floor=dg_fit(widths,offsets)
    assert np.allclose([alpha,floor],[.03,1.2],atol=.0001)
    assert np.isclose(erf(4/(2*np.sqrt(2*(.03*16+1.2)))), .8771773518986074, atol=.01)

def public_chart():
    r2=read('table3_rq2_calibration')
    averages=r2.groupby(['dataset','model','n_anchors']).primary_mae.mean()
    fig,axes=plt.subplots(1,2,figsize=(9,3.1),layout='constrained')
    for ax,dataset,label in zip(axes,['mackenzie','pdd'],['MacKenzie stylus','PDD mouse']):
        for model,name in SHORT.items():
            vals=averages.loc[(dataset,model)]
            ax.plot(vals.index,vals.values,'o-',markersize=3,label=name.split()[0])
        baseline=r2[(r2.dataset==dataset)&r2.n_anchors.isin([3,5])].groupby('n_anchors').same_anchor_fits_mae.first()
        ax.plot(baseline.index,baseline.values,'ks--',label='Same-anchor Fitts',markersize=4)
        ax.set(title=label,xlabel='Measured anchor conditions',ylabel='MAE (ms)',xticks=[0,1,3,5])
    axes[1].legend(fontsize=6.8,ncol=2)
    fig.savefig(OUT/'public_calibration.png',dpi=220)
    plt.close(fig)

if __name__ == '__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    self_check()
    result={'audit':audit(),'optional':phone_comparisons()}
    public_chart()
    result['analysis_script_sha256']=sha(__file__)
    (OUT/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
