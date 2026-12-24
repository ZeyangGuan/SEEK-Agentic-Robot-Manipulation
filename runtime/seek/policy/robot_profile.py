from functools import lru_cache
import json
import os
from pathlib import Path


TEXT_FIELDS = ('robot', 'frames', 'strategy', 'gripper', 'execution', 'row', 'tool', 'support')
FIELDS = TEXT_FIELDS + ('tool_geometry', 'policy_ends_episode')

COMPLETE_DECISION = """or {'kind':'complete','reason':'current evidence that every task requirement is met'} to END this episode as finished.
complete is terminal: the current state is scored and this rollout cannot resume.
"""
COMPLETE_GUIDANCE = """The environment reports neither success nor the end of the task. End the episode yourself:
return complete from decide, or set the act field complete to the supporting reason with actions=[].
Do so once current observations support every task requirement.
Further motion after that can undo a finished task. Reaching the step limit also ends the episode.
"""


def check_profile(value):
    if not isinstance(value, dict) or set(value) - set(FIELDS):
        raise ValueError(f'A robot profile is an object with fields from {FIELDS}')
    for name in TEXT_FIELDS:
        if name in value and (not isinstance(value[name], str) or not value[name].strip()):
            raise ValueError(f'{name} is nonempty text')
    if 'tool_geometry' in value and not isinstance(value['tool_geometry'], dict):
        raise ValueError('tool_geometry is an object')
    if ('tool' in value) != ('tool_geometry' in value):
        raise ValueError('tool and tool_geometry are given together')
    if type(value.get('policy_ends_episode', False)) is not bool:
        raise ValueError('policy_ends_episode is true or false')
    return value


@lru_cache(maxsize=1)
def robot_profile():
    path = os.environ.get('SEEK_ROBOT_PROFILE')
    return check_profile(json.loads(Path(path).read_text(encoding='utf-8'))) if path else {}


def described(name, default):
    return robot_profile().get(name, default)


def policy_ends_episode():
    return robot_profile().get('policy_ends_episode', False)
