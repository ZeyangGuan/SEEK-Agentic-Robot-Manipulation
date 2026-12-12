import json
import gzip
import unittest
from unittest.mock import patch

from policy_fixture import PolicyFixture
from seek.policy.experience_access import lookup
from seek.policy.execution_policy import Model
from seek.policy.snapshot_io import atomic_json, load_snapshot
from tools.review import review


class SnapshotTest(PolicyFixture, unittest.TestCase):
    def test_full_receipts_and_input_survive_checkpoint(self):
        m = self.model
        original = m.seek_input.read_bytes()
        for i in range(320):
            m.seek_bank['transitions'].append(dict(
                id=f'e1:t{i}', episode=1, end=i + 1, reason=f'grip{i}',
                before={'id': f'e1:s{i}'}, after={'id': f'e1:s{i + 1}'}))
        m._checkpoint_memory('history')
        reloaded = json.loads(m.seek_output.read_bytes())
        for word, ids in [('grip2', []), ('', ['e1:t2']), ('grip', [])]:
            self.assertEqual(lookup(m.seek_bank, word, ids, 4), lookup(reloaded, word, ids, 4))
        self.assertEqual(lookup(reloaded, 'grip2', [], 1)['records'][0]['evidence']['id'], 'e1:t2')
        self.assertEqual(gzip.decompress(m._seek_input_snapshot), original)
        self.assertEqual(m.seek_base, json.loads(original))
        self.assertEqual(m.seek_input.read_bytes(), original)

    def test_frozen_snapshots_across_encodings(self):
        template = self.model.seek_input.read_bytes()
        encoded = gzip.compress(template, compresslevel=6, mtime=12345)
        for input_gz in (False, True):
            for output_gz in (False, True):
                src = self.root / ('incoming.json.gz' if input_gz else 'incoming.json')
                dst = self.root / ('outgoing.json.gz' if output_gz else 'outgoing.json')
                src.write_bytes(encoded if input_gz else template)
                with patch.dict('os.environ', SEEK_FREEZE_LEARNING='1', SEEK_MEMORY=str(src), SEEK_OUTPUT=str(dst)):
                    m = Model(dict(model='offline', task_name='general_pickup'))
                    m._checkpoint_memory('format')
                self.assertEqual(load_snapshot(dst), json.loads(template))
                if output_gz and input_gz:
                    self.assertEqual(dst.read_bytes(), encoded)
                if not output_gz:
                    self.assertEqual(dst.read_bytes(), template)

    def test_review_keeps_compressed_snapshot_readable(self):
        m = self.model
        m._context()
        path = self.root / 'memory_1.json.gz'
        m.seek_bank['episodes'].append(dict(episode=1, final_step=m.step))
        atomic_json(path, m.seek_bank)
        proposal = dict(decision='keep', reason='retain reviewed skill', program=None, revert_id=None)
        def reply(endpoint, token, payload, receipt, folder):
            receipt['requests'] = 1
            return {'output': [dict(type='function_call', name='review_mechanism', arguments=json.dumps(proposal))]}
        with patch('tools.review.send_review', side_effect=reply):
            result = review(self.root, dict(episode=1, trace=str(m.episode_dir), final_step=m.step, score=0))
        self.assertTrue(result['outcome']['accepted'], result)
        self.assertEqual(load_snapshot(path)['transitions'], m.seek_bank['transitions'])
        self.assertTrue((self.root / 'review_1' / 'input_memory.json.gz').is_file())
