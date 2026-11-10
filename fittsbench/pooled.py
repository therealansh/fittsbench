"""Export validated, participant-weighted collected conditions for the fresh campaign."""

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from .core import file_hash, id_shannon, write_csv, write_json
from .heldout import validate


def pool(sessions, variant):
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    geometry = {}
    postures = defaultdict(Counter)
    for payload in sessions:
        validate(payload)
        identity = (payload['participant_id'], payload['session_id'])
        if identity in seen:
            raise ValueError('Duplicate session in comparison archive')
        seen.add(identity)
        postures[payload['device']][payload['posture']] += 1
        for row in payload['trials']:
            cid = row['cond_id']
            dims = (row['amplitude_mm'], row['width_mm'], row['target_height_mm'])
            if cid in geometry and geometry[cid] != dims:
                raise ValueError('Condition geometry differs between sessions')
            geometry[cid] = dims
        for condition in payload['condition_order']:
            cid = condition['cond_id']
            trials = [t for t in payload['trials'] if t['cond_id'] == cid]
            groups[(payload['device'], cid)][payload['participant_id']].append(
                (statistics.mean(t['time_ms'] for t in trials),
                 statistics.mean(not t['hit'] for t in trials), len(trials)))
    rows = []
    for (device, cid), people in sorted(groups.items()):
        a, w, height = geometry[cid]
        posture = '; '.join(f'{name}: {count} sessions' for name, count in sorted(postures[device].items()))
        rows.append(dict(dataset=f'collected_{device}_{variant}', device=device, posture=posture,
                         cond_id=cid, distance=a, width=w, target_height_mm=height, geom_units='mm',
                         distance_px='', width_px='', id_shannon=id_shannon(a, w), nominal_id='',
                         time_ms=statistics.mean(statistics.mean(s[0] for s in runs) for runs in people.values()),
                         err_rate=statistics.mean(statistics.mean(s[1] for s in runs) for runs in people.values()),
                         n=len(people), n_attempts=sum(s[2] for runs in people.values() for s in runs),
                         time_var='recorded_pointing_task_interval', source=f'collected_{variant}'))
    return rows


def export(root, destination):
    paths = [root / 'data/comparisons' / f'{v}-P-1GJN7I.json' for v in ('including', 'excluding')]
    archives = [json.loads(p.read_text()) for p in paths]
    expected = [s for s in archives[0]['sessions'] if s['participant_id'] != 'P-1GJN7I']
    if archives[1]['sessions'] != expected or len(expected) != len(archives[0]['sessions']) - 1:
        raise ValueError('Comparison must differ by exactly the P-1GJN7I session')
    rows = []
    for variant, archive in zip(('including', 'excluding'), archives):
        if archive['n_sessions'] != len(archive['sessions']) or archive['n_recorded_attempts'] != sum(
                len(s['trials']) for s in archive['sessions']):
            raise ValueError('Archive counts do not match its contents')
        rows.extend(pool(archive['sessions'], variant))
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / 'collected_conditions.csv', rows, list(rows[0]))
    write_json(destination / 'collected_provenance.json', {
        'sources': {str(p): file_hash(p) for p in paths},
        'aggregation': 'Mean sessions within participant, then equal participant weight within device. Mixed postures retained.',
        'inclusion': 'All recorded attempts, including misses; practice excluded. Legacy, pilot and study pooled.',
        'protocol_note': 'Collectors differ in practice and validated starting presses; original metadata retained.',
        'pilot_identity': 'P-PJGQPK and P-1DOFVN belong to the same person on different devices.',
        'participants_note': 'Counts within devices are not an overall count of unique people.',
        'sessions': [{'participant_id': s['participant_id'], 'session_id': s['session_id'],
                      'device': s['device'], 'posture': s['posture'], 'schema_version': s['schema_version'],
                      'collection_purpose': s.get('collection_purpose', 'legacy'),
                      'attempts': len(s['trials'])} for s in archives[0]['sessions']]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    export(Path(__file__).resolve().parents[1], args.output)
