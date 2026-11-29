"""Rigid C1 fixtures and per-physics-tick geometry checks for legacy tasks."""

from contextlib import ExitStack, contextmanager
from importlib import import_module
import json
from pathlib import Path
import sys
from unittest.mock import patch


PLATE = '/World/SampleBox'
CHUNK_TICKS = 32
OVERLAP_TOLERANCE_M = 1.e-6


def apply_fixture_layer(stage, root):
    """Use the same C1 fixture overrides in the station and in generated scenes."""
    layer = (Path(root) / 'env/sim/c1_task_fixtures.usda').resolve(strict=True).as_posix()
    layers = stage.GetRootLayer().subLayerPaths
    if layer not in layers:
        layers.insert(0, layer)


def configure_stage(scene, root):
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics
    from shelf_guard import enable_fixed_shelf

    stage = Usd.Stage.Open(str(scene))
    apply_fixture_layer(stage, root)
    plate = stage.GetPrimAtPath(PLATE)
    if not plate or not plate.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError('Missing rigid C1 plate body')
    body = UsdPhysics.RigidBodyAPI(plate)
    # Keep the close-task plate kinematic until its measured grasp reset releases it.
    body.CreateRigidBodyEnabledAttr(True).Set(True)
    PhysxSchema.PhysxRigidBodyAPI.Apply(plate).CreateEnableCCDAttr(True).Set(True)
    path = PLATE + '/Colliders/SolidInterior'
    cube = UsdGeom.Cube.Get(stage, path)
    if not cube:
        if stage.GetPrimAtPath(path):
            raise RuntimeError('Plate SolidInterior exists but is not a cube')
        # Match the accepted retrieval state's inset blocker. Existing outer
        # plate colliders still supply the side contacts and material.
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.)
        cube.MakeInvisible()
        cube.AddTranslateOp().Set(Gf.Vec3d(0., 0., .02145))
        cube.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(.0798, .1218, .0397))
        collider = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
        collider.CreateContactOffsetAttr(.0008)
        collider.CreateRestOffsetAttr(0.)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True).Set(True)
    enable_fixed_shelf(stage)


class GeometryAudit:
    def __init__(self, env, task, side):
        import numpy as np
        from pxr import UsdGeom
        from shelf_guard import Guard

        self.env, self.side, self.task = env, side, task
        if env.plate != PLATE or env.actor != 'R1':
            raise RuntimeError('Unexpected robot or plate in C1 geometry audit')
        self.shelf = Guard(env)
        _, self.hulls = side.build_mesh_guard(env)
        # The skirt reaches the surround. The tops of the inner well walls
        # extend a fraction above it, where the inner well footprint is solid
        # for purposes of prohibiting fingers from entering the plate.
        wells = UsdGeom.Mesh.Get(env.stage, PLATE + '/OpenWells_8x12')
        if not wells:
            raise RuntimeError('Missing plate well meshes')
        local = np.linalg.solve(env.world(PLATE), env.world(str(wells.GetPath())))
        vertices = np.asarray(wells.GetPointsAttr().Get()) @ local[:3, :3].T + local[:3, 3]
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        lo[2] = max(hull[3][2] for hull in self.hulls)
        if hi[2] > lo[2]:
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            self.hulls.append(side._hull(corners))
        self.plate_lo = np.min([hull[2] for hull in self.hulls], axis=0)
        self.plate_hi = np.max([hull[3] for hull in self.hulls], axis=0)

        self.meshes = []
        wanted = {f'{hand}_gripper_{finger}_{part}_link' for hand in ('left', 'right')
                  for finger in ('l', 'r') for part in ('finger', 'knuckle', 'inner_knuckle')}
        wanted.update(('left_arm_link7', 'right_arm_link7'))
        found = set()
        for index, (link, group) in enumerate(zip(self.shelf.links, self.shelf.geo)):
            name = link.GetName()
            if name not in wanted:
                continue
            for path, center, radius, points, faces in group:
                prim = env.stage.GetPrimAtPath(path)
                if '/visuals/' in path and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible:
                    self.meshes.append((index, path, center, radius, points, faces))
                    found.add(name)
        if found != wanted:
            raise RuntimeError(f'Missing gripper visual meshes: {sorted(wanted - found)}')
        self.plates = []
        self.checked = 0
        self.last_tick = None
        self.plate_overlap = 0.
        self.plate_location = None
        self.shelf_intersections = 0
        self.shelf_margin_failures = 0

    def capture(self):
        tick = self.env.tick
        if self.last_tick is not None and tick != self.last_tick + 1:
            raise RuntimeError('Non-consecutive physics ticks in C1 geometry audit')
        self.last_tick = tick
        self.shelf.capture()
        self.plates.append(self.env.world(PLATE))
        if len(self.plates) >= CHUNK_TICKS:
            self.check_chunk()

    def check_chunk(self):
        import numpy as np

        if not self.plates:
            return
        frames = np.asarray(self.shelf.frames)
        ticks = np.asarray(self.shelf.ticks)
        shelf = self.shelf.audit(frames, ticks, margin=.001 if self.task == 'pick' else 0.)
        self.shelf_intersections += shelf['intersecting_tick_count']
        self.shelf_margin_failures += shelf['margin_violations']
        relative = np.linalg.inv(np.asarray(self.plates))[:, None] @ frames
        for index, path, center, radius, points, faces in self.meshes:
            matrices = relative[:, index]
            rotation = matrices[:, :3, :3]
            translation = matrices[:, :3, 3]
            centers = rotation @ center + translation
            radii = abs(rotation) @ radius
            near = np.all(centers - radii <= self.plate_hi, axis=1) & np.all(centers + radii >= self.plate_lo, axis=1)
            for frame in np.flatnonzero(near):
                vertices = points @ rotation[frame].T + translation[frame]
                depth = max(self.side._mesh_hull_depth(vertices, faces, hull) for hull in self.hulls)
                if depth > self.plate_overlap:
                    self.plate_overlap = float(depth)
                    self.plate_location = [int(ticks[frame]), path]
        self.checked += len(ticks)
        self.shelf.ticks.clear()
        self.shelf.frames.clear()
        self.plates.clear()

    def finish(self):
        self.check_chunk()
        tolerance = OVERLAP_TOLERANCE_M
        contacts = len(self.shelf.contacts)
        passed = (self.checked > 1 and self.shelf.drift <= 1.e-6 and not self.shelf_intersections
                  and (self.task != 'pick' or not (self.shelf_margin_failures or contacts))
                  and self.plate_overlap <= tolerance)
        return {'passed': bool(passed), 'ticks_checked': self.checked, 'physics_hz': 120,
                'rigid_plate_inset_collider': PLATE + '/Colliders/SolidInterior',
                'shelf_kinematic': True, 'shelf_transform_drift': self.shelf.drift,
                'shelf_intersecting_ticks': self.shelf_intersections, 'shelf_contact_ticks': contacts,
                'shelf_margin_violation_ticks': self.shelf_margin_failures,
                'plate_visual_mesh_overlap_m': self.plate_overlap, 'plate_overlap_tolerance_m': tolerance,
                'worst_plate_overlap': self.plate_location, 'gripper_visual_meshes': len(self.meshes)}


@contextmanager
def protect(root, task, case):
    """Attach a guard to the one legacy attempt; import Isaac modules lazily."""
    stage_module = import_module('c1_110_stage')
    compose = stage_module.make_layer
    source = Path(root) / 'batches' / 'left_side_place_160_v8'
    case = Path(case)
    audit = None

    with ExitStack() as stack:
        def compose_checked(*args, **kwargs):
            scene = compose(*args, **kwargs)
            configure_stage(scene, root)
            with patch.object(sys, 'path', [str(source), *sys.path]):
                side = import_module('c1_side_place_preview')
            if Path(side.__file__).resolve() != (source / 'c1_side_place_preview.py').resolve(strict=True):
                raise RuntimeError('Unexpected Place geometry implementation')
            # The shared solver uses this threshold to trigger its exact
            # triangle depth fallback. Tighten it only for this legacy attempt.
            stack.enter_context(patch.object(side, 'MAX_VISUAL_OVERLAP_M', OVERLAP_TOLERANCE_M))
            episode = import_module('env.controller.simulator_core').Episode
            collect = import_module('experts.collect')
            physics_ticks = episode.ticks
            export = collect.finish

            def guarded_ticks(env, count):
                nonlocal audit
                if audit is None:
                    audit = GeometryAudit(env, task, side)
                    audit.capture()
                for _ in range(count):
                    physics_ticks(env, 1)
                    audit.capture()
                    if task == 'pick' and (audit.shelf_intersections or audit.shelf_margin_failures
                                           or audit.shelf.contacts):
                        report = audit.finish()
                        (case / 'geometry_audit.json').write_text(
                            json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
                        raise RuntimeError('Retrieval stopped at the fridge shelf clearance limit')

            def checked_finish(env, folder, result):
                if audit is None or audit.env is not env or Path(folder) != case:
                    raise RuntimeError('C1 geometry audit missing at export')
                report = audit.finish()
                result['geometry_audit'] = report
                (case / 'geometry_audit.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
                if report['passed']:
                    return export(env, folder, result)
                result.update(passed=False)
                result.setdefault('reason', 'Rigid shelf or visible gripper/plate geometry failed verification')
                (case / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf8')

            stack.enter_context(patch.object(episode, 'ticks', guarded_ticks))
            stack.enter_context(patch.object(collect, 'finish', checked_finish))
            return scene

        stack.enter_context(patch.object(stage_module, 'make_layer', compose_checked))
        yield
