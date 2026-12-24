from .rigid_geometry import box_relation
from .robot_profile import described


TOOL_GEOMETRY = dict(
    frame='link6', units='meters', finger_direction=[1, 0, 0], opening_axis=[0, 1, 0],
    inner_pad_x=[0.142570, 0.157570], inner_pad_z=[-0.010605, 0.007724],
    inner_pad_y_at_zero_joint=[0.000402, -0.000406],
    finger_joint_range=[0.0, 0.044],
    outer_bounds={'base': [[-1e-08, -0.087, -0.03], [0.084, 0.087, 0.0303048]], 'fingers_at_zero_joint': [[[0.07157, 0.00040158, -0.03064009], [0.15757001, 0.03775159, 0.03035992]], [[0.07157, -0.03775559, -0.03064015], [0.15757001, -0.00040558, 0.03035986]]], 'finger_joint_axes': [[0, 1, 0], [0, -1, 0]]},
)

TOOL_TEXT = '''ctx.tool_geometry gives fixed X5 hardware geometry in the observed link6 frame.
Each inner pad spans inner_pad_x and inner_pad_z. With measured gripper joints [j7,j8],
the two inner-face y coordinates are inner_pad_y_at_zero_joint + [j7,-j8].
Use bounds = ctx['tool_geometry']['outer_bounds'] for the whole-tool geometry.
bounds['base'] and bounds['fingers_at_zero_joint'] are axis-aligned mesh envelopes
in link6. The joint axes are bounds['finger_joint_axes'], in the same nested object.
For finger i, translate bounds['fingers_at_zero_joint'][i] by
bounds['finger_joint_axes'][i] times measured gripper_joint_positions[i]
(or the candidate joint position when evaluating a proposed opening).
Transform all eight corners by the EE pose when comparing tool space with visible
surface bounds.
These envelopes cover the whole tool, include empty space, and are not contact measurements.
ctx.tool_base_relation compares the two fixed base envelopes at the current observed
EE poses. Motion queries return result.tool_base_relations for current and candidate
poses plus axis_gap_change_m. A positive axis gap certifies base-box separation;
overlap is only a possible interference cue. Use actual response and RGB to interpret
it, including when a useful hold by one arm obstructs the other's goal. The control
program can compare current/candidate relations when choosing coordinated passage,
separation or useful work by the other arm. Geometry alone does not reject an action
or prevent departure from overlap. Fingers, arm links and swept paths are not checked.
For a local tool point r, its environment position is ee_xyz + R(ee_quaternion) * r;
to place it at a visually estimated point g, the link6 target is g - R(q) * r.
These dimensions replace guessed EE-to-finger offsets; they do not supply object
height, contact, retention or an ideal grasp point. Choose contact from current RGB.
'''


def tool_geometry():
    return described('tool_geometry', TOOL_GEOMETRY)


def tool_bounds():
    geometry = tool_geometry()
    return geometry if 'outer_bounds' in geometry else None


def tool_base_relation(robot):
    if tool_bounds() is None:
        return None
    poses = [[float(value) for value in robot[arm+'_ee_pose']] for arm in ('left', 'right')]
    bounds = tool_geometry()['outer_bounds']['base']
    return dict(box_relation(poses[0], bounds, poses[1], bounds),
                basis='fixed_tool_base_envelopes_and_supplied_ee_poses',
                scope='Tool bases only; excludes fingers, arm links, objects and swept paths. '
                      'Envelope overlap is not a contact measurement or an execution prohibition.')


def tool_base_motion_relation(current, candidate):
    before, after = tool_base_relation(current), tool_base_relation(candidate)
    if before is None:
        return None
    return dict(current=before, candidate=after,
                axis_gap_change_m=after['axis_gap_m']-before['axis_gap_m'])
