import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import policy_fixture as fixture
import test_frozen_evaluation as frozen
from seek.policy import robot_profile
from seek.policy.execution_policy import feedback_interface, program_interface
from seek.policy.manipulation_contract import ROW, control_objective
from seek.policy.mechanism_program import ProgramError, validate_decision
from seek.policy.prediction_horizon import prediction_budget
from seek.policy.robot_prompt import control_prompt
from seek.policy.tool_geometry import tool_base_relation

PROFILE = dict(
    robot='a single-arm Franka Panda', frames='EE means the fingertip point. ', strategy='Use the right arm.',
    gripper='0 closed, 1 open.', execution='Each row is a completed motion. ', row='Arms take turns.',
    tool='ctx.tool_geometry gives the finger axes in the fingertip frame.\n',
    tool_geometry=dict(frame='fingertip', finger_direction=[0, 0, -1], opening_axis=[0, 1, 0]),
    support='The table top is 0.0 m.\n', policy_ends_episode=True)


class RobotProfileTest(unittest.TestCase):
    def use(self, profile):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / 'robot.json'
        path.write_text(json.dumps(profile))
        os.environ['SEEK_ROBOT_PROFILE'] = str(path)
        robot_profile.robot_profile.cache_clear()

    def setUp(self):
        self.addCleanup(robot_profile.robot_profile.cache_clear)
        self.addCleanup(os.environ.pop, 'SEEK_ROBOT_PROFILE', None)
        os.environ.pop('SEEK_ROBOT_PROFILE', None)
        robot_profile.robot_profile.cache_clear()

    def test_default_text_has_no_placeholders_and_no_completion(self):
        text = program_interface() + feedback_interface()
        self.assertNotIn('__', text.replace('__init__', ''))
        self.assertIn('fixed X5 hardware geometry', text)
        self.assertIn(ROW, control_objective())
        self.assertNotIn("'kind':'complete'", text)
        with self.assertRaises(ProgramError):
            validate_decision(dict(kind='complete', reason='done'))

    def test_task_text_is_read_from_either_configuration(self):
        from seek.policy.dialogue_policy import load_config
        document = dict(official_task_prompt='Close the lid.', official_task_documentation_version='v1',
                        official_task_documentation_source='host')
        self.assertEqual(load_config(None, dict(document, task_name='lid')).official_task_prompt, 'Close the lid.')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'harness.json'
            path.write_text(json.dumps(document))
            self.assertEqual(load_config(path, {}).official_task_prompt, 'Close the lid.')
            with self.assertRaises(ValueError):
                load_config(path, dict(official_task_prompt='Open the lid.'))

    def test_profile_replaces_every_robot_statement(self):
        self.use(PROFILE)
        from seek.policy.dialogue_policy import DialogueConfig
        text = control_prompt(DialogueConfig()) + program_interface() + feedback_interface() + control_objective()
        self.assertIn('Arms take turns.', text)
        for stale in ('one environment step with both arms', 'X5', 'link6', '0.765', '25Hz', 'until the environment ends', 'until native end', '__'):
            self.assertNotIn(stale, text)
        self.assertIn("'kind':'complete'", text)
        validate_decision(dict(kind='complete', reason='done'))
        self.assertIsNone(tool_base_relation({}))

    def test_bad_profiles_are_refused(self):
        for bad in (dict(unknown=1), dict(tool='x'), dict(robot=''), dict(policy_ends_episode=1)):
            self.use(bad)
            with self.assertRaises(ValueError):
                robot_profile.robot_profile()

    def test_budget_follows_native_steps(self):
        self.assertEqual(prediction_budget(5, 34, 35)['max_actions_this_call'], 1)


class CompletionTest(unittest.TestCase):
    observe = fixture.PolicyFixture.observe
    action = fixture.PolicyFixture.action
    response = frozen.FrozenTests.response

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / 'robot.json'
        path.write_text(json.dumps(PROFILE))
        environment = patch.dict(os.environ, SEEK_ROBOT_PROFILE=str(path))
        environment.start()
        self.addCleanup(environment.stop)
        robot_profile.robot_profile.cache_clear()
        self.addCleanup(robot_profile.robot_profile.cache_clear)
        fixture.PolicyFixture.setUp(self)
        self.addCleanup(fixture.PolicyFixture.tearDown, self)

    def reply(self, **fields):
        response = self.response(actions=[])
        call = next(item for item in response['output'] if item.get('type') == 'function_call')
        call['arguments'] = json.dumps(dict(json.loads(call['arguments']), **fields))
        return response

    def test_model_reply_ends_the_episode(self):
        with patch.object(self.model, '_request', side_effect=None, return_value=self.reply(complete='The cup is on the tray.')):
            packet = self.model.get_action()
        self.assertEqual((packet['kind'], packet['termination']), ('episode_outcome', 'complete'))
        self.assertEqual(self.model.seek_bank['episode_outcomes'][-1]['reason'], 'The cup is on the tray.')

    def test_program_ends_the_episode(self):
        program = dict(source="def decide(ctx,state):\n return {'kind':'complete','reason':'measured'}",
                       description='Stop', evidence_ids=['e1:s0'])
        with patch.object(self.model, '_request', side_effect=None, return_value=self.reply(program=program, complete=None)):
            packet = self.model.get_action()
        self.assertEqual(packet['termination'], 'complete')

    def test_native_steps_reach_the_context(self):
        self.model.archive[0].update(max_episode_steps=35, native_steps_used=33)
        context = self.model._context()
        self.assertEqual(context['native_steps_used'], 33)
        self.assertEqual(context['prediction_budget']['remaining_steps'], 2)
        self.assertEqual(context['tool_geometry']['frame'], 'fingertip')


if __name__ == '__main__':
    unittest.main()
