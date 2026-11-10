import copy
import json
from pathlib import Path
import unittest

from fittsbench.pooled import pool


class PooledTests(unittest.TestCase):
    def test_equal_participant_weight_and_duplicate_rejection(self):
        root = Path(__file__).resolve().parents[1]
        source = json.loads(next(root.glob('heldout-P-1QI4C8-*.json')).read_text())
        sessions = []
        for person, session, timing in [('one', 'a', 100), ('one', 'b', 300), ('two', 'c', 600)]:
            payload = copy.deepcopy(source)
            payload.update(participant_id=person, session_id=session)
            for trial in payload['trials']:
                trial['time_ms'] = timing
            sessions.append(payload)
        rows = pool(sessions, 'including')
        self.assertTrue(all(row['time_ms'] == 400 and row['n'] == 2 for row in rows))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            pool(sessions + sessions[:1], 'including')
