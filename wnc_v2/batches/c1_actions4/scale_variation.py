"""Sample and verify the physical reset for each C1 scale-up slot."""

import numpy as np


TASKS = ('open', 'pick', 'close', 'place')
BASE = '/World/R1/base_link'
PLATE = '/World/SampleBox'
BED = '/World/Table/Nest/Seat/Bed'
DIRECTIONS = ((0, 1), (0, -1), (1, 0), (-1, 0),
              (1, 1), (1, -1), (-1, 1), (-1, -1), (1, 1), (-1, -1))
BANDS = {'open': (.012, .025), 'pick': (.007, .017),
         'close': (.012, .025), 'place': (.0013, .0030)}
PROFILES = {'open': (6, 14, 8, 10, 14, 6), 'pick': (0, 1, 0, 1, 0, 1),
            'close': (0, 2, 0, 2, 2, 0), 'place': (2, 2, 3, 2, 3, 2)}
RETRY_SCALE = (1., 1., .84, .75, .65, .56)
SCALE90 = 'c1_scale90'
SCALE90_DIRECTIONS = DIRECTIONS[:8]*11 + (DIRECTIONS[4], DIRECTIONS[7])
SCALE90_RETRY_SCALE = RETRY_SCALE + (.72, .62, .55, .72, .60, .52)
SCALE90_RESERVES = {'open': (14, 14, 6, 8, 14, 6), 'pick': (0, 1, 0, 1, 0, 1),
                    'close': (2, 2, 0, 2, 2, 0), 'place': (2, 3, 2, 2, 3, 2)}
SCALE90_PLATE_ORDER = np.random.default_rng(261190003).permutation(len(SCALE90_DIRECTIONS))
SCALE90_HOLDER_ORDER = np.random.default_rng(261190005).permutation(len(SCALE90_DIRECTIONS))


def batch_size(name):
    return len(SCALE90_DIRECTIONS) if name == SCALE90 else len(DIRECTIONS)


def attempt_count(name):
    return len(SCALE90_RETRY_SCALE) if name == SCALE90 else len(RETRY_SCALE)


def make_scale90_reset(task, slot, attempt):
    seed = 261190000 + 10000*TASKS.index(task) + 100*slot + attempt
    rng = np.random.default_rng(seed)
    direction = np.array(SCALE90_DIRECTIONS[slot], dtype=float) * rng.uniform(.84, 1.16, 2)
    direction /= np.linalg.norm(direction)
    low, high = BANDS[task]
    repeats = SCALE90_DIRECTIONS.count(SCALE90_DIRECTIONS[slot])
    fraction = (slot//8 + rng.uniform(.15, .85))/repeats
    shrink = SCALE90_RETRY_SCALE[attempt]
    magnitude = (low + (high-low)*fraction)*shrink
    profiles = PROFILES[task] + SCALE90_RESERVES[task]
    plan = {'task': task, 'slot': slot, 'attempt': attempt, 'seed': seed,
            'profile': profiles[attempt], 'robot_local_xy_m': (direction*magnitude).round(8).tolist()}
    if task == 'pick':
        forward, left = SCALE90_DIRECTIONS[SCALE90_PLATE_ORDER[slot]]
        plan['plate_offset_world_xy_m'] = [round(-left*rng.uniform(.010, .015)*shrink, 8),
                                          round(forward*rng.uniform(.008, .012)*shrink, 8)]
    if task == 'place':
        side = 1 if SCALE90_HOLDER_ORDER[slot] < len(SCALE90_DIRECTIONS)//2 else -1
        plan['holder_offset_world_x_m'] = round(side*rng.uniform(.001, .0025)*shrink, 8)
    return plan


def make_reset(task, slot, attempt, *, batch='c1_scale10'):
    if task not in TASKS or not 0 <= slot < batch_size(batch) or not 0 <= attempt < attempt_count(batch):
        raise ValueError('Unknown C1 reset slot')
    if batch == SCALE90:
        return make_scale90_reset(task, slot, attempt)
    index = TASKS.index(task)
    seed = 261128100 + 1000*index + 10*slot + attempt
    rng = np.random.default_rng(seed)
    direction = np.asarray(DIRECTIONS[slot], dtype=float)
    direction *= rng.uniform(.84, 1.16, size=2)
    direction /= np.linalg.norm(direction)
    low, high = BANDS[task]
    magnitude = rng.uniform(low, high)
    if slot in (4, 7):
        magnitude = rng.uniform(low, low+.14*(high-low))
    if slot >= 8:
        magnitude = rng.uniform(high-.14*(high-low), high)
    plan = {'task': task, 'slot': slot, 'attempt': attempt, 'seed': seed,
            'profile': PROFILES[task][attempt],
            'robot_local_xy_m': (direction*magnitude*RETRY_SCALE[attempt]).round(8).tolist()}
    if task == 'pick':
        permutation = np.random.default_rng(261128124).permutation(10)
        forward, left = DIRECTIONS[permutation[slot]]
        plan['plate_offset_world_xy_m'] = [
            round(-left*rng.uniform(.010, .015)*RETRY_SCALE[attempt], 8),
            round(forward*rng.uniform(.008, .012)*RETRY_SCALE[attempt], 8),
        ]
    if task == 'place':
        permutation = np.random.default_rng(261128126).permutation(10)
        sign = 1 if permutation[slot] < 5 else -1
        plan['holder_offset_world_x_m'] = round(sign*rng.uniform(.001, .0025)*RETRY_SCALE[attempt], 8)
    return plan


def stage_pose(stage, path):
    from pxr import UsdGeom

    prim = stage.GetPrimAtPath(path)
    if not prim:
        raise RuntimeError(f'Reset prim is missing: {path}')
    return np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).T


def world_delta(stage, plan):
    base = stage_pose(stage, BASE)
    yaw = np.arctan2(base[1, 0], base[0, 0])
    x, y = np.cos(yaw), np.sin(yaw)
    return np.array([[x, -y], [y, x]]) @ plan['robot_local_xy_m']


def shift(stage, path, field, delta):
    attribute = stage.GetPrimAtPath(path).GetAttribute(field)
    old = attribute.Get()
    if old is None or not attribute.Set(type(old)(*(np.asarray(old)+delta).tolist())):
        raise RuntimeError(f'Could not shift {path}.{field}')


def shift_base(stage, plan):
    delta = world_delta(stage, plan)
    shift(stage, '/World/R1', 'xformOp:translate', np.r_[delta, 0.])
    shift(stage, '/World/StationBrake', 'physics:localPos0', np.r_[delta, 0.])
    return delta


def shift_holder(stage, plan):
    table = stage_pose(stage, '/World/Table')
    displacement = [plan['holder_offset_world_x_m'], 0., 0.]
    local = np.linalg.solve(table[:3, :3], displacement)
    shift(stage, '/World/Table/Nest', 'xformOp:translate', local)


def expected_reset(stage, plan, delta):
    base = stage_pose(stage, BASE)
    expected = {'requested': plan, 'robot_offset_world_xy_m': delta.tolist(),
                'robot_world_xy_m': base[:2, 3].tolist()}
    if plan['task'] == 'pick':
        expected['plate_world_xy_m'] = stage_pose(stage, PLATE)[:2, 3].tolist()
    if plan['task'] == 'place':
        expected['holder_world_xy_m'] = stage_pose(stage, BED)[:2, 3].tolist()
    return expected


def measure_reset(episode, expected):
    base = episode.world(BASE)
    measured = {'robot_world_xy_m': base[:2, 3].tolist(),
                'robot_yaw_rad': float(np.arctan2(base[1, 0], base[0, 0]))}
    for key, path in (('plate_world_xy_m', PLATE), ('holder_world_xy_m', BED)):
        if key in expected:
            measured[key] = episode.world(path)[:2, 3].tolist()
    for key, value in measured.items():
        if key in expected and np.linalg.norm(np.asarray(value)-expected[key]) > .0015:
            raise RuntimeError(f'Settled reset did not match {key}: {value} vs {expected[key]}')
    return {'requested': expected['requested'], 'authored': expected, **measured}
