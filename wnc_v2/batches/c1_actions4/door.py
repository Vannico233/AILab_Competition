"""Short Open and Close rules expressed entirely as TCP and gripper intents."""

import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


DOOR = '/World/UpperDoor'
PADDLE = DOOR + '/Handle/Paddle'
TOOL_FRAME = '/World/R1/{hand}_arm_link7'

# Actual terminal states measured in the two paired-paddle v2 attempts.
# Both rotated the door past 41 degrees while retaining two-finger contact.
PULL_ENDPOINTS = (
    ((0.6464, -0.6482, -0.3783, -2.3256, 0.2492, 0.6869, 1.6217),
     (-0.1541, -0.3398, 0.9721)),
    ((-0.1964, -0.1039, 0.7216, -2.4002, -1.4281, 0.7339, 0.0245),
     (-0.1225, -0.3150, 0.9957)),
)

# Seven revolute offsets from the accepted physical v5/open_6 ready pose
# to its first left pregrasp. Keep the proven elbow and wrist branch when
# the other arm has just moved and slightly perturbed the measured start.
ENTRY_JOINT_OFFSETS = np.array([-2.29698681,.42384724,1.76162983,.49083714,
                               -.44110025,-.56081319,1.46560560])
ENTRY_CLEARANCE_OFFSETS = np.array([-2.38828,1.42094,1.65351,-.89708,
                                   -.28689,-.35767,1.38879])


def entry_seed(episode, *, clearance=False):
    offsets = ENTRY_CLEARANCE_OFFSETS if clearance else ENTRY_JOINT_OFFSETS
    return offsets + np.array([
        episode.dc.get_dof_position(episode.dof(f'left_arm_joint{i}')) for i in range(1,8)])


def entry_clearance(goal):
    waypoint = goal.copy()
    waypoint[:3, 3] += [-.002,-.327,.007]
    waypoint[:3,:3] = waypoint[:3,:3] @ Rotation.from_euler('x',12.,degrees=True).as_matrix()
    return waypoint


def _angle(episode):
    return float(episode.angle('UpperDoor', 'z'))


def _leaf_at(episode, degrees):
    pose = episode.world(DOOR).copy()
    turn = Rotation.from_euler('z', degrees - _angle(episode), degrees=True)
    pose[:3, :3] = turn.as_matrix() @ pose[:3, :3]
    return pose


def _closed_opening(episode, hand):
    prim = episode.stage.GetPrimAtPath(f'/World/{episode.actor}/joints/{hand}_gripper_joint')
    lower, upper = [math.radians(prim.GetAttribute(f'physics:{limit}Limit').Get())
                    for limit in ('lower', 'upper')]
    return float(np.clip((upper - 1.65) / (upper - lower), 0.0, 1.0))


def _open_reference(episode, reference):
    """Convert the accepted rigid-link snapshots to their calibrated TCP frames."""
    reference = Path(reference)
    hand_link = TOOL_FRAME.format(hand='left').replace('/R1/', f'/{episode.actor}/')
    mount = np.linalg.solve(episode.world(hand_link), episode.tcp('left'))
    with np.load(reference/'motion.npz', allow_pickle=False) as source:
        paths = source['paths'].tolist()
        frames = source['frames'].astype(float)
        tick_index = {int(tick): i for i, tick in enumerate(source['ticks'])}
        tool = frames[:, paths.index(hand_link)] @ mount
        door = frames[:, paths.index(DOOR)]
    return tool, door, tick_index


def _measured_pull_target(episode, mode, hinge_offset):
    from env.controller.simulator_core import fk

    measured_joints, measured_position = PULL_ENDPOINTS[mode]
    chain = episode.chains['left']
    current = np.array([episode.dc.get_dof_position(episode.dof(f'left_arm_joint{i}'))
                        for i in range(1, 8)])
    mount = episode.tcp('left') @ np.linalg.inv(fk(chain, current))
    target = mount @ fk(chain, np.asarray(measured_joints))
    target[:3, 3] = np.asarray(measured_position) + hinge_offset
    return target


def _between(first, second, fraction):
    transform = first.copy()
    transform[:3, 3] = first[:3, 3] + fraction * (second[:3, 3] - first[:3, 3])
    advance = Rotation.from_matrix(first[:3, :3].T @ second[:3, :3]).as_rotvec()
    transform[:3, :3] = first[:3, :3] @ Rotation.from_rotvec(fraction * advance).as_matrix()
    return transform


def _open(episode, reference, profile):
    hand = 'left'
    tool, door, ticks = _open_reference(episode, reference)
    opening = _closed_opening(episode, hand)
    fallback = None if profile < 5 else (profile - 5) % len(PULL_ENDPOINTS)
    hinge_offset = episode.world(DOOR)[:3, 3] - door[ticks[0], :3, 3]

    def match(tick):
        index = ticks[tick]
        return episode.world(DOOR) @ np.linalg.solve(door[index], tool[index])

    # The nominal reset leaves the fingers open. An exceptional reset uses
    # the same actuator explicitly and spends its extra decision here.
    joint = episode.dof('left_gripper_joint')
    reset_grip = episode.dc.get_dof_position(joint)
    needs_open = reset_grip > .08
    if needs_open:
        yield 'grip', hand, 1.0
    pregrasp = profile % 3 == 1 if fallback is None else fallback == 1
    if pregrasp and not needs_open:
        yield 'move', hand, match(420)
    yield 'move', hand, match(480)
    if abs(_angle(episode)) > 5.0:
        raise RuntimeError('Door disturbed before grasp')
    yield 'grip', hand, opening
    if not episode.both(hand, PADDLE):
        raise RuntimeError('Both fingers must contact the paddle before pulling')

    held = np.linalg.solve(episode.world(DOOR), episode.tcp(hand))
    pull_targets = (14., 27., 41.) if fallback is None and profile % 3 == 2 and not needs_open else (20., 41.)
    for angle in pull_targets:
        if angle == 41. and fallback is not None:
            target = _measured_pull_target(episode, fallback, hinge_offset)
        else:
            target = _leaf_at(episode, angle) @ held
        yield 'move', hand, target
        if not episode.both(hand, PADDLE):
            raise RuntimeError(f'Left fingers lost the paddle during pull at {_angle(episode):.1f}°')
    if not 36. <= _angle(episode) <= 45.:
        raise RuntimeError(f'Pull stopped at {_angle(episode):.1f}°')

    yield 'grip', hand, 1.0
    if episode.both(hand, PADDLE):
        raise RuntimeError('Paddle still clamped after opening fingers')
    # Retract upward, cross the free edge outside the panel, and approach the
    # inside face above the handle. These moves are individually executed.
    yield 'move', hand, match(1980)
    yield 'grip', hand, opening
    yield 'move', hand, match(2140)
    yield 'move', hand, match(2220)

    # Points sampled on the verified push, with fixed world endpoint targets
    # so the panel can move only through physically simulated finger contact.
    if fallback is None:
        early = (2400, 2420, 2460) if profile % 3 != 1 else (2380, 2420, 2480)
        sweep = [tool[ticks[check]] for check in early]
        hinge_offset = episode.world(DOOR)[:3, 3] - door[ticks[early[0]], :3, 3]
    else:
        # The measured endpoints divide the hardest original push segment more
        # evenly. The spare decision in the direct profile engages the leaf.
        # The raised-wrist pilot spends its extra decision on the right arm.
        # Advance the second push target and keep the final withdrawal and done.
        short_push = {8:.62, 10:.87, 12:.87, 14:.78}
        sweep = [tool[ticks[2400]], _between(tool[ticks[2420]], tool[ticks[2440]], short_push.get(profile,.36))]
        if profile not in short_push:
            sweep.append(_between(tool[ticks[2440]], tool[ticks[2460]], .72))
        if fallback == 0 and not needs_open:
            sweep.insert(0, tool[ticks[2360]])
    for pose in sweep:
        target = pose.copy()
        target[:3, 3] += hinge_offset
        yield 'move', hand, target
        print('OPEN_PUSH_ANGLE',round(_angle(episode),3),flush=True)
        if _angle(episode) >= 92.:
            break
    if _angle(episode) <= 87.:
        raise RuntimeError(f'Inside-face push did not sufficiently open the door: {_angle(episode):.1f}°')
    yield 'move', hand, match(2840)
    yield ('done',)


def _close(episode, reference, profile, randomized):
    reference = Path(reference)
    rows = [json.loads(line)['action'] for line in (reference/'turns.jsonl').read_text().splitlines()]
    base = episode.link('base_link')
    if randomized:
        with np.load(reference/'decision_poses.npz', allow_pickle=False) as source:
            index = source['prims'].tolist().index('/World/R1/base_link')
            base = source['poses'][0,index].astype(float)
    targets = []
    for action in rows:
        if action['op'] != 'move_tcp' or action['hand'] != 'right':
            continue
        matrix = np.eye(4)
        matrix[:3, 3] = action['xyz']
        matrix[:3, :3] = Rotation.from_quat(action['quat_xyzw']).as_matrix()
        targets.append(base @ matrix)
    if len(targets) < 3:
        raise RuntimeError('Missing close approach, push or retreat in the source trial')
    if not episode.both('left', episode.plate):
        raise RuntimeError('Close reset has not secured the plate')
    yield 'grip', 'right', _closed_opening(episode, 'right')
    yield 'move', 'right', targets[0]

    for target in targets[1:-1]:
        if _angle(episode) < 3.:
            break
        yield 'move', 'right', target
    if _angle(episode) > 4.:
        for angle in ((32., 2.) if profile % 2 == 0 else (48., 22., 1.)):
            if _angle(episode) <= angle + .5:
                continue
            point = _leaf_at(episode, angle) @ np.array([-.51, .014, .07, 1.])
            target = targets[0].copy()
            target[:3, 3] = point[:3] - [0., .035, 0.]
            yield 'move', 'right', target

    target = episode.tcp('right').copy()
    target[:3, 3] += [.025, -.025, 0.] if profile >= 2 else [0., -.08, .045]
    yield 'move', 'right', target
    yield ('done',)


def plan(task, episode, reference, profile=0, *, randomized=False):
    """Yield only public six-action poses, calibrated openings and terminal intents."""
    if task == 'open':
        yield from _open(episode, reference, profile)
    elif task == 'close':
        yield from _close(episode, reference, profile, randomized)
    else:
        raise ValueError(f'Unknown door task {task!r}')
