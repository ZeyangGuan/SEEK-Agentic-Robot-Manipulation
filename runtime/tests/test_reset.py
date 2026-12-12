import gzip
import json
import os
import unittest
from unittest.mock import patch

from policy_fixture import PolicyFixture
from seek.policy.execution_policy import Model
from seek.policy.snapshot_io import atomic_json, load_snapshot, snapshot_path


class ResetSnapshotTest(PolicyFixture, unittest.TestCase):
    def test_reset_restores_snapshot_and_discards_nested_changes(self):
        for frozen, adapt in [('0', '0'), ('1', '0'), ('1', '1')]:
            for ext in ('.json', '.json.gz'):
                src = self.root / ('snapshot' + ext)
                saved = json.loads(self.model.seek_input.read_bytes())
                saved['transitions'].append({'episode': 1, 'id': 'e1:t0', 'before': {'id': 'original'}})
                atomic_json(src, saved)
                raw = src.read_bytes()
                with patch.dict(os.environ, SEEK_MEMORY=str(src), SEEK_EPISODE='2',
                                SEEK_FREEZE_LEARNING=frozen, SEEK_EPISODE_ADAPTATION=adapt):
                    m = Model(dict(model='offline', task_name='general_pickup'))
                    for _ in range(3):
                        m.seek_bank['transitions'][0]['before']['id'] = 'changed'
                        m.seek_bank['transitions'].append({'episode': 2})
                        m.seek_state['stale'] = True
                        m.seek_history.append('stale')
                        m.reset()
                        self.assertEqual(m.seek_bank['transitions'], saved['transitions'])
                        self.assertEqual(m.seek_base, saved)
                        self.assertFalse(m.seek_state)
                        self.assertFalse(m.seek_history)
                        self.assertEqual(src.read_bytes(), raw)

    def test_ambiguous_paths_and_invalid_gzip(self):
        plain, compressed = self.root/'memory_2.json', self.root/'memory_2.json.gz'
        atomic_json(plain, {'data': 1})
        compressed.write_bytes(b'invalid compressed data')
        with self.assertRaises(ValueError):
            snapshot_path(self.root, 2)
        with self.assertRaises(gzip.BadGzipFile):
            load_snapshot(compressed)

    def test_preserve_existing_snapshot_on_failed_replace(self):
        dst = self.root/'memory_3.json.gz'
        atomic_json(dst, {'data': 3})
        with patch('pathlib.Path.replace', side_effect=OSError('simulated write error')):
            with self.assertRaises(OSError):
                atomic_json(dst, {'data': 4})
        self.assertEqual(load_snapshot(dst), {'data': 3})
        self.assertEqual(list(self.root.glob('.*.tmp')), [])
