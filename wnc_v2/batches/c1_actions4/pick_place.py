"""Short TCP waypoints for the fixed C1 retrieval and left-hand placement rigs."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


BED = '/World/Table/Nest/Seat/Bed'
BASE = '/World/R1/base_link'
WRIST = '/World/R1/left_arm_link7'
PLATE = '/World/SampleBox'


class Reference:
    def __init__(self, directory):
        directory = Path(directory)
        rows = [json.loads(line) for line in (directory/'turns.jsonl').read_text(encoding='utf-8').splitlines()]
        with np.load(directory/'decision_poses.npz', allow_pickle=False) as raw:
            names = raw['prims'].tolist()
            poses = raw['poses']
        base, wrist, plate = (names.index(path) for path in (BASE, WRIST, PLATE))
        if len(rows) != len(poses):
            raise ValueError('Reference decisions and geometry do not match')
        self.tcp = {}
        self.plate = {}
        for row, frame in zip(rows, poses):
            action = row['action']
            key = action.get('name', action['op'])
            state = row['context']['proprio']['left']
            local = np.eye(4)
            local[:3, :3] = Rotation.from_quat(state['quat_xyzw']).as_matrix()
            local[:3, 3] = state['xyz']
            self.tcp[key] = frame[base] @ local
            self.plate[key] = frame[plate].astype(float)
        self.wrist_to_tcp = np.linalg.solve(poses[0, wrist], next(iter(self.tcp.values())))
        self.pinch_rad = next((r['context']['proprio']['left']['gripper_rad'] for r in rows
                               if r['action'].get('name') == 'lift_plate'), None)
        self.directory = directory

    def arm_waypoints(self, requested_ticks):
        with np.load(self.directory/'motion.npz', allow_pickle=False) as raw:
            wrist = raw['paths'].tolist().index(WRIST)
            ticks = raw['ticks']
            frames = raw['frames']
        for tick in requested_ticks:
            index = int(np.argmin(abs(ticks - tick)))
            yield frames[index, wrist] @ self.wrist_to_tcp


def left_target(pose):
    return ('move', 'left', pose)


def normalized_opening(episode, radians):
    joint = episode.stage.GetPrimAtPath(f'/World/{episode.actor}/joints/left_gripper_joint')
    limits = np.deg2rad([joint.GetAttribute(name).Get() for name in ('physics:lowerLimit', 'physics:upperLimit')])
    lower, upper = limits
    if not np.isfinite(limits).all() or upper <= lower:
        raise ValueError('Invalid authored left gripper limits')
    return float(np.clip((upper - radians)/(upper - lower), 0.0, 1.0))


def pick(episode, ref, profile, randomized=False):
    if episode.angle('UpperDoor', 'z') < 75.0:
        raise RuntimeError('Retrieval requires the shelf opening to be clear')
    plate = episode.world(episode.plate).copy()
    shelf_offset = plate @ np.linalg.inv(ref.plate['approach_shelf'])
    yield ('grip', 'left', 1.0)

    # Stay outside the opening while rolling and raising the wrist; insert only
    # after aligning with the shelf. Preserve that safe branch near the lip.
    entry_ticks = (180, 280) if profile == 0 else (140, 200, 280)
    for tick, pose in zip(entry_ticks,ref.arm_waypoints(entry_ticks)):
        if randomized and tick==entry_ticks[-1]:
            pose = pose.copy()
            pose[0,3] += shelf_offset[0,3]
        yield left_target(pose)
    yield left_target(shelf_offset @ ref.tcp['pinch_plate'])
    yield ('grip', 'left', normalized_opening(episode, ref.pinch_rad + .13))
    if not episode.both('left', episode.plate):
        raise RuntimeError('Pick did not obtain a bilateral side grasp')

    lifted = episode.tcp('left').copy()
    lifted[2, 3] += .065
    yield left_target(lifted)
    if not episode.both('left', episode.plate):
        raise RuntimeError('Pick lost the plate during lift')

    # Follow the existing outward withdrawal corridor with a sparse set of poses.
    # The hand turns as the elbow moves away from the cabinet side.
    exit_ticks = (1160, 1520) if profile == 0 else (940, 1220, 1460, 1680)
    correction = episode.tcp('left')[:3, 3] - ref.tcp['withdraw_plate'][:3, 3]
    for pose in (*ref.arm_waypoints(exit_ticks), ref.tcp['done']):
        target = pose.copy()
        target[:3, 3] += correction
        if randomized and pose is ref.tcp['done']:
            target[1,3] -= max(0.,correction[1])
        yield left_target(target)
        if not episode.both('left', episode.plate):
            raise RuntimeError('Pick lost the plate while withdrawing')
    yield ('done',)


def holder_pose(episode, reference_plate):
    bed = episode.world(BED)
    axes = bed[:3, :3]
    scales = np.linalg.norm(axes, axis=0)
    along = axes[:, int(np.argmax(scales[:2]))]
    vertical = axes[:, 2]/scales[2]
    along = along / np.linalg.norm(along)
    if along @ reference_plate[:3, 1] < 0.:
        along *= -1.
    seat = np.eye(4)
    seat[:3, 3] = bed[:3, 3] + .5 * axes[:, 2]
    seat[:3, :3] = np.column_stack((np.cross(along, vertical), along, vertical))
    return seat


def supported_by_bed(episode):
    # PhysX can report either a rigid-body path or its child collider.
    return any(
        any(path == episode.plate or path.startswith(episode.plate + '/') for path in pair)
        and any(path == BED or path.startswith(BED + '/') for path in pair)
        for pair in episode.contact
    )


def fixture_on_gripper(episode):
    prefix = f'/World/{episode.actor}/left_gripper_'
    return any(any(path.startswith(prefix) for path in pair)
               and any(path.startswith('/World/Table/Nest/Seat/End') for path in pair)
               for pair in episode.contact)


def place_between_rails(episode, ref, profile):
    if not episode.both('left', episode.plate):
        raise RuntimeError('Place requires the verified initial exterior pinch')
    seat = holder_pose(episode, ref.plate['release_plate'])
    center, up = seat[:3, 3], seat[:3, 2]
    along = seat[:3, 1].copy()
    initial_plate = episode.world(episode.plate)
    if along @ (episode.tcp('left')[:3, 3] - center) < 0.:
        along *= -1.

    def carry_target(point):
        goal = seat.copy()
        goal[:3, 3] = point
        plate_to_tcp = np.linalg.solve(episode.world(episode.plate), episode.tcp('left'))
        return goal @ plate_to_tcp

    staging = center + .080*along + .114*up
    if profile == 3:
        yield left_target(carry_target((initial_plate[:3, 3] + staging)/2))
    yield left_target(carry_target(staging))
    yield left_target(carry_target(center + .114*up))

    # The rail aperture leaves roughly half a millimetre on each side. Use the
    # aligned, supported reference wrist rather than inheriting the broad transit
    # servo's yaw error at the start of the approach between the rails.
    vertical = ref.tcp['seat_plate'].copy()
    vertical[:3, 3] += center - ref.plate['seat_plate'][:3, 3]
    live_vertical = carry_target(center)
    vertical[:3, 3] += up * ((live_vertical[:3, 3] - vertical[:3, 3]) @ up)
    if profile == 3:
        difference = live_vertical[:3, 3] - vertical[:3, 3]
        lateral = difference - up*(difference @ up)
        vertical[:3, 3] += np.clip(lateral, -.00030, .00030)

    def at_height(height):
        target = vertical.copy()
        target[:3, 3] += height*up
        return left_target(target)

    yield at_height(.038)
    yield at_height(.012)
    # Match the established near-seat preload by using the public gripper action.
    yield ('grip', 'left', normalized_opening(episode, .7523))
    for height in (.006, .002, -.00015, -.00035):
        if supported_by_bed(episode):
            break
        if fixture_on_gripper(episode) or not episode.both('left', episode.plate):
            raise RuntimeError('Invalid gripper/rail clearance or lost pinch during vertical placement')
        yield at_height(height)
    if not supported_by_bed(episode) or fixture_on_gripper(episode):
        raise RuntimeError('Place did not settle on the bed with both fingers clear of the rails')
    yield ('grip', 'left', 1.0)

    tcp = episode.tcp('left').copy()
    pull = tcp[:3, 0] - up * (tcp[:3, 0] @ up)
    pull /= np.linalg.norm(pull)
    for distance in (.040, .125):
        target = tcp.copy()
        target[:3, 3] -= distance*pull
        yield left_target(target)
    yield ('done',)


def place(episode, ref, profile):
    if profile >= 2:
        yield from place_between_rails(episode, ref, profile)
        return
    if not episode.both('left', episode.plate):
        raise RuntimeError('Place requires the verified initial exterior pinch')
    seat = holder_pose(episode, ref.plate['release_plate'])
    up = seat[:3, 2]
    along = seat[:3, 1].copy()
    if along @ (episode.tcp('left')[:3, 3] - seat[:3, 3]) < 0.:
        along *= -1.

    def carry_target(center):
        plate_to_tcp = np.linalg.solve(episode.world(episode.plate), episode.tcp('left'))
        goal = seat.copy()
        goal[:3, 3] = center
        return left_target(goal @ plate_to_tcp)

    center = seat[:3, 3]
    staging = center + .080*along + .114*up
    # The plate clears the rails at the elevated lateral alignment and crosses
    # the fixture only along its long axis before lowering.
    if profile:
        initial = episode.world(episode.plate)[:3, 3]
        yield carry_target((initial + staging)/2)
    yield carry_target(staging)
    yield carry_target(center + .114*up)
    yield carry_target(center + .015*up)

    # Hold outside side contact until the measured plate is physically supported.
    # A second explicit endpoint can compensate for early servo convergence.
    for depth in (-.0006, -.0013, -.0018):
        if supported_by_bed(episode):
            break
        if not episode.both('left', episode.plate):
            raise RuntimeError('Place lost the plate before the holder took its weight')
        yield carry_target(center + depth*up)
    if not supported_by_bed(episode):
        raise RuntimeError('Place did not settle onto the holder bed')
    yield ('grip', 'left', 1.0)

    tcp = episode.tcp('left').copy()
    pull = tcp[:3, 0] - up*(tcp[:3, 0] @ up)
    pull /= np.linalg.norm(pull)
    for distance in ((.045, .125) if profile else (.125,)):
        target = tcp.copy()
        target[:3, 3] -= distance*pull
        yield left_target(target)
    yield ('done',)


def plan(task, episode, reference, profile=0, *, randomized=False):
    """Yield public action intents, updating only from live physical measurements."""
    ref = Reference(reference)
    if task == 'pick':
        yield from pick(episode,ref,profile,randomized)
    elif task == 'place':
        yield from place(episode,ref,profile)
    else:
        raise ValueError(f'Unknown plate task {task!r}')
