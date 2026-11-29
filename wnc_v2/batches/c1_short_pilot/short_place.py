"""Re-record pilot Place trajectories with fewer free-space approach decisions."""

import importlib
import json
from pathlib import Path
import sys
from types import FunctionType
from unittest.mock import patch


GROUPS = ('station', 'hold_pose', 'grasp_offset', 'fixture', 'lateral', 'yaw', 'rim', 'release')
VARIANT_NAMES = {'0': 'baseline', '1': 'direct', '2': 'staged'}
APPROACH_CAPS = {
    'baseline': None,
    'direct': (3, 1),
    'staged': (5, 2),
    'gentle': (-1, -1),
    'axial_gentle': (None, 'interior'),
    'compact': (None, 'last_seed'),
    'short_descent': None,
    'short_withdraw': None,
}
APPROVED_REVISION = 'left_side_place_160_v8'
DESCENT_HEIGHTS = (
    .092, .075, .057, .050, .042, .035, .030, .027, .024, .021, .018, .016, .014,
    .012, .010, .009, .008, .007, .006, .005, .004, .00355, .00310, .00265, .00220,
    .00175, .00130, .00085,
)


class ApproachSpacing:
    """Change only the two calls to linspace that choose approach waypoints."""

    def __init__(self, numpy, caps):
        self.numpy = numpy
        self.caps = caps
        self.segments = []

    def __getattr__(self, name):
        return getattr(self.numpy, name)

    def linspace(self, start, stop, samples):
        index = len(self.segments)
        if index >= 2 or (start, stop) != (0., 1.) or samples < 2:
            raise RuntimeError('Unexpected waypoint sampling in the approved Place controller')
        waypoints = samples - 1
        cap = waypoints if self.caps is None else self.caps[index]
        if cap is None:
            cap = waypoints
        if cap in ('interior', 'last_seed'):
            grid = self.numpy.linspace(start, stop, samples)
            if waypoints == 1:
                raise RuntimeError('Expected multiple high-hover axial waypoints')
            # Keep at least one seeded waypoint and the unchanged closing guide.
            omitted = waypoints if cap == 'last_seed' else max(1, waypoints - 2)
            self.segments.append({'original': waypoints, 'pilot': waypoints - 1, 'omitted': omitted})
            return self.numpy.delete(grid, omitted)

        chosen = max(1, waypoints + cap) if cap < 0 else min(waypoints, cap)
        self.segments.append({'original': waypoints, 'pilot': chosen})
        if cap < 0 and chosen < waypoints:
            grid = self.numpy.linspace(start, stop, samples)
            return self.numpy.delete(grid, waypoints // 2)
        return self.numpy.linspace(start, stop, chosen + 1)


def compact_descent(code, sparse=False):
    """Retain all contact checkpoints and reduce only free-space descent stops."""
    if code.co_consts.count(DESCENT_HEIGHTS) != 1:
        raise RuntimeError('Unexpected descent checkpoints in the approved Place controller')
    if sparse:
        keep = (.092, .057, .030, .018, .014)
        reduced = tuple(height for height in DESCENT_HEIGHTS if height in keep or height <= .012)
    else:
        reduced = tuple(height for height in DESCENT_HEIGHTS if height != .050)
    return code.replace(co_consts=tuple(reduced if value == DESCENT_HEIGHTS else value for value in code.co_consts))


def approved_plan(root, group, slot):
    if group not in GROUPS or type(slot) is not int or not 0 <= slot < 20:
        raise ValueError(f'Unknown Place sample {group}/{slot}')
    original = root / 'dataset' / 'left_side_place_160' / group / f'sample_{slot:02}'
    plan = json.loads((original / 'variation.json').read_bytes())
    result = json.loads((original / 'result.json').read_bytes())
    if (plan.get('task') != 'place' or plan.get('group') != group or plan.get('slot') != slot
            or type(plan.get('seed')) is not int or result.get('passed') is not True
            or result.get('physical_passed') is not True or result.get('seed') != plan['seed']):
        raise ValueError(f'{original} is not an accepted Place seed')
    return original, plan


def approved_module(root):
    directory = root / 'batches' / APPROVED_REVISION
    source = (directory / 'c1_side_place_batch.py').resolve(strict=True)
    sys.path.insert(0, str(directory))
    try:
        module = importlib.import_module('c1_side_place_batch')
    finally:
        sys.path.remove(str(directory))
    preview = sys.modules[module.SidePlace.__module__]
    if (Path(module.__file__).resolve() != source or module.C1.resolve() != root
            or Path(preview.__file__).resolve() != (directory / 'c1_side_place_preview.py').resolve()):
        raise RuntimeError(f'Expected the frozen v8 Place collector under {directory}')
    return module


def run(root, case, group, slot, reserve=None, variant='staged', grip_rest_um=None):
    root, case = Path(root).resolve(strict=True), Path(case).resolve()
    variant = VARIANT_NAMES.get(str(variant), variant)
    if variant not in APPROACH_CAPS:
        raise ValueError(f'Unknown Place pilot variant {variant!r}')
    if root not in case.parents:
        raise ValueError(f'Place pilot output must be under {root}')
    original, accepted = approved_plan(root, group, slot)
    batch = approved_module(root)
    if reserve is not None and (type(reserve) is not int or not 0 <= reserve <= batch.RESERVES):
        raise ValueError(f'Reserve must be between 0 and {batch.RESERVES}')
    plan = accepted if reserve in (None, accepted.get('reserve', 0)) else batch.parameters(group, slot, reserve)

    # Give this one function a private NumPy binding. Its IK, contact callbacks,
    # descent thresholds, recovery branches and rendering stay in the frozen code.
    direct_place = batch.SidePlace.direct_place
    spacing = ApproachSpacing(direct_place.__globals__['np'], APPROACH_CAPS[variant])
    code = direct_place.__code__
    if variant in ('compact', 'short_descent'):
        code = compact_descent(code, sparse=variant == 'short_descent')
    if variant == 'short_withdraw':
        exits = (.030, .075, .121)
        if code.co_consts.count(exits) != 1:
            raise RuntimeError('Unexpected withdrawal points in the approved Place controller')
        code = code.replace(co_consts=tuple((.030, .121) if value == exits else value for value in code.co_consts))
    pilot_policy = FunctionType(code, dict(direct_place.__globals__, np=spacing),
                                direct_place.__name__, direct_place.__defaults__, direct_place.__closure__)
    case.mkdir(parents=True, exist_ok=False)
    import isaacsim
    simulation_app = isaacsim.SimulationApp
    configure = batch.calibrate_side_pinch

    def app_for_case(config):
        return simulation_app(dict(config, create_new_stage=False, fast_shutdown=True))

    def calibrate_for_case(scene):
        configure(scene)
        from pxr import Usd
        from short_geometry import apply_fixture_layer

        stage = Usd.Stage.Open(str(scene))
        apply_fixture_layer(stage, root)
        if grip_rest_um is not None:
            for face in ('Side0', 'Side1'):
                path = f'/World/SampleBox/Colliders/{face}'
                offset = stage.GetPrimAtPath(path).GetAttribute('physxCollision:restOffset')
                if not offset or not offset.Set(grip_rest_um / 1_000_000):
                    raise RuntimeError(f'Could not calibrate exterior side contact {path}')
        if not stage.GetRootLayer().Save():
            raise RuntimeError('Could not save calibrated Place contacts')

    with (patch.object(batch.SidePlace, 'direct_place', pilot_policy), patch.object(sys, 'argv', sys.argv[:1]),
          patch.object(isaacsim, 'SimulationApp', app_for_case), patch.object(batch, 'calibrate_side_pinch', calibrate_for_case)):
        code = batch.episode(case, plan)
    if code:
        result = json.loads((case / 'result.json').read_bytes())
        raise RuntimeError(f'Place pilot failed with code {code}: {result.get("reason", "unknown failure")}')
    result, rows = batch.validate(case, plan)
    if len(spacing.segments) != 2:
        raise RuntimeError('Place pilot did not execute both actual approach phases')
    original_steps = None
    if plan == accepted:
        with (original / 'turns.jsonl').open(encoding='utf-8') as source:
            original_steps = sum(1 for line in source if line.strip())
    receipt = {
        'task': 'place', 'group': group, 'slot': slot, 'seed': plan['seed'],
        'reserve': plan.get('reserve', 0), 'variant': variant, 'passed': True,
        'original_steps': original_steps, 'steps': len(rows),
        'approach_waypoints': spacing.segments,
        'xy_error_m': result['xy_error_m'], 'final_drift_m': result['final_drift_m'],
        'visible_overlap_m': result['visible_mesh_audit']['maximum_overlap_m'],
    }
    batch.storage.save_json(case / 'short_place_pilot.json', receipt)
    return receipt
