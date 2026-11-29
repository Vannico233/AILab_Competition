"""Calibrate the real left-hand side pinch used while R1 closes the door."""

from contextlib import ExitStack, contextmanager
from importlib import import_module
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

from short_geometry import OVERLAP_TOLERANCE_M, PLATE


PINCH_TARGET = .7545
PINCH_LIMIT = .756
TCP_DEPTH_M = .04610
TCP_CENTER_SHIFT_M = .000325
SIDE_REST_OFFSET_M = .00055
HOLD_CHECK_TICKS = 120
PLACE_STATION_01_XYZ = (.047801998064, -.000073626, -.024657974858)
PLACE_STATION_01_XYZW = (-.000266106, -.001748962, .707729314, -.706481485)
POSE_VARIANTS = ('place_station_01', 'approximate')


def configure_close_stage(path):
    from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade

    stage = Usd.Stage.Open(str(path))
    joint = UsdPhysics.RevoluteJoint.Get(stage, '/World/R1/joints/left_gripper_joint')
    if not joint:
        raise RuntimeError('Close requires the authored left gripper hinge')
    joint.CreateUpperLimitAttr(math.degrees(PINCH_LIMIT)).Set(math.degrees(PINCH_LIMIT))
    drive = UsdPhysics.DriveAPI.Get(joint.GetPrim(), 'angular')
    drive.CreateStiffnessAttr(12.).Set(12.)
    material = UsdShade.Material.Define(stage, '/World/CloseSideGripMaterial')
    friction = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    friction.CreateStaticFrictionAttr(1.30)
    friction.CreateDynamicFrictionAttr(1.0)
    PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr('max')
    for face in ('Side0', 'Side1'):
        collider = stage.GetPrimAtPath(f'{PLATE}/Colliders/{face}')
        if not collider or not UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get():
            raise RuntimeError(f'Close requires active physical Side0 and Side1 colliders: {face}')
        offsets = PhysxSchema.PhysxCollisionAPI.Apply(collider)
        offsets.CreateContactOffsetAttr(.002).Set(.002)
        offsets.CreateRestOffsetAttr(SIDE_REST_OFFSET_M).Set(SIDE_REST_OFFSET_M)
        UsdShade.MaterialBindingAPI.Apply(collider).Bind(material, materialPurpose='physics')
    if not stage.GetRootLayer().Save():
        raise RuntimeError('Could not save calibrated Close side contacts')


def opposite_side_contacts(env):
    sides = []
    for finger in ('l', 'r'):
        link = f'/World/{env.actor}/left_gripper_{finger}_finger_link/'
        sides.append({side for side in (0, 1) if any(
            f'{env.plate}/Colliders/Side{side}' in pair and any(path.startswith(link) for path in pair)
            for pair in env.contact)})
    return tuple(sorted(group) for group in sides)


def paired(sides):
    return (0 in sides[0] and 1 in sides[1]) or (1 in sides[0] and 0 in sides[1])


def reset_supported_pinch(env, side, pose_variant='place_station_01'):
    import numpy as np
    from omni.isaac.dynamic_control import _dynamic_control
    from pxr import PhysxSchema
    from scipy.spatial.transform import Rotation
    from env.controller.simulator_core import Miss

    targets = {}
    for hand, other in (('left', 'right'), ('right', 'left')):
        for index in range(1, 8):
            old = env.stage.GetPrimAtPath(f'/World/R1/joints/{other}_arm_joint{index}')
            targets[f'{hand}_arm_joint{index}'] = -math.radians(old.GetAttribute('drive:angular:physics:targetPosition').Get())
    env.posture(targets)
    prim = env.stage.GetPrimAtPath(env.plate)
    support = env.P.RigidBodyAPI(prim).GetKinematicEnabledAttr()
    if not support.Get():
        raise Miss('Close plate requires its kinematic reset support until paired contact')
    gravity = PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
    gravity.Set(True)
    env.grip('left', False)
    axes, center = env.reset_plate_pose()
    tcp = env.tcp('left')
    if pose_variant == 'place_station_01':
        # The recorded transform is plate coordinates expressed in left TCP.
        # Use it after the stock reset has moved the arm into the Close stance.
        axes = tcp[:3, :3] @ Rotation.from_quat(PLACE_STATION_01_XYZW).as_matrix()
        center = tcp[:3, :3] @ np.asarray(PLACE_STATION_01_XYZ) + tcp[:3, 3]
        target_depth = PLACE_STATION_01_XYZ[0]
    else:
        center = np.asarray(center) + (TCP_DEPTH_M - .043) * axes[:, 1] + TCP_CENTER_SHIFT_M * tcp[:3, 1]
        target_depth = TCP_DEPTH_M
    tcp_in_plate_x = axes.T @ tcp[:3, 0]
    tcp_in_plate_position = axes.T @ (tcp[:3, 3] - center)
    if tcp_in_plate_x[1] < .96 or abs(tcp_in_plate_position[1] + .043) > .018:
        raise Miss(f'Close calibration pose failed legacy side-grasp alignment: {tcp_in_plate_position.tolist()}')
    rotation = Rotation.from_matrix(axes).as_quat()
    handle = env.dc.get_rigid_body(env.plate)
    state = _dynamic_control.Transform()
    state.p, state.r = tuple(center), tuple(rotation)
    env.dc.set_rigid_body_pose(handle, state)
    prim.GetAttribute('xformOp:translate').Set(env.gf.Vec3d(*center))
    prim.GetAttribute('xformOp:orient').Set(env.gf.Quatf(float(rotation[3]), env.gf.Vec3f(*rotation[:3])))
    env.ticks(20)
    env.dc.set_rigid_body_linear_velocity(handle, (0., 0., 0.))
    env.dc.set_rigid_body_angular_velocity(handle, (0., 0., 0.))
    mesh = side.build_mesh_guard(env)
    maximum_overlap = 0.
    motor = env.dof('left_gripper_joint')
    target = float(env.dc.get_dof_position(motor))
    first_pinch = None
    observed_sides = [set(), set()]

    def observe_contacts():
        contacts = opposite_side_contacts(env)
        for seen, now in zip(observed_sides, contacts):
            seen.update(now)
        return contacts

    def diagnostics():
        local = np.linalg.solve(env.tcp('left'), env.world(env.plate))
        finger_prefix = f'/World/{env.actor}/left_gripper_'
        pairs = sorted(pair for pair in env.contact if any(path.startswith(env.plate + '/') for path in pair)
                       and any(path.startswith(finger_prefix) and '_finger_link/' in path for path in pair))
        return {'pose_variant': pose_variant, 'tick': int(env.tick), 'target_rad': target,
                'measured_jaw_rad': float(env.dc.get_dof_position(motor)),
                'finger_side_contacts': observe_contacts(), 'finger_sides_seen': [sorted(sides) for sides in observed_sides],
                'finger_plate_contact_pairs': pairs, 'paired_contact_tick': first_pinch,
                'plate_depth_target_m': target_depth, 'plate_offset_in_left_tcp_m': local[:3, 3].tolist(),
                'plate_quat_xyzw_in_left_tcp': Rotation.from_matrix(local[:3, :3]).as_quat().tolist(),
                'maximum_sampled_visual_overlap_m': maximum_overlap}

    def write_report(report):
        (env.case / 'close_grasp_calibration.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf8')

    def fail(reason):
        report = diagnostics()
        write_report(dict(report, passed=False, reason=reason))
        raise Miss(f'{reason}; tick {report["tick"]}, commanded/measured jaw '
                   f'{target:.6f}/{report["measured_jaw_rad"]:.6f} rad, sides {report["finger_side_contacts"]}, '
                   f'previously seen {report["finger_sides_seen"]}')

    def clearance():
        nonlocal maximum_overlap
        depth, path = side.mesh_clearance_m(env, mesh)
        maximum_overlap = max(maximum_overlap, float(depth))
        if depth > OVERLAP_TOLERANCE_M:
            fail(f'Close pinch visible overlap {depth * 1e3:.4f} mm: {path}')

    clearance()
    ramp = np.r_[np.arange(.04, .700, .04), np.arange(.700, .745, .004),
                 np.arange(.745, PINCH_TARGET, .0005), PINCH_TARGET, PINCH_LIMIT]
    for target in ramp:
        target = float(target)
        env.dc.set_dof_position_target(motor, target)
        # Give the reduced-stiffness jaw time to reach its conservative cap.
        for _ in range(6 if target == PINCH_LIMIT else 1):
            env.ticks(8)
            clearance()
            contacts = observe_contacts()
            if paired(contacts) and first_pinch is None:
                first_pinch = env.tick
        if paired(contacts):
            if target >= PINCH_TARGET:
                break
    else:
        fail('Close pinch did not establish opposing exterior side contacts within the jaw limit')

    support.Set(False)
    env.ticks(20)
    gravity.Set(False)
    env.ticks(60)
    if support.Get() or gravity.Get():
        fail('Close plate did not switch to real dynamic holding under gravity')
    initial = np.linalg.solve(env.tcp('left'), env.world(env.plate))
    max_drift = 0.
    for _ in range(HOLD_CHECK_TICKS // 6):
        env.ticks(6)
        contacts = observe_contacts()
        if not paired(contacts):
            fail('Close lost opposing plate side contacts after gravity release')
        clearance()
        measured = np.linalg.solve(env.tcp('left'), env.world(env.plate))
        max_drift = max(max_drift, float(np.linalg.norm(measured[:3, 3] - initial[:3, 3])))
        if max_drift > .006:
            fail(f'Close plate drifted under gravity by {max_drift * 1e3:.2f} mm')
    write_report(dict(diagnostics(), passed=True, under_gravity_ticks=HOLD_CHECK_TICKS, maximum_drift_m=max_drift))
    env.carry = True


@contextmanager
def calibrated_close_grasp(root, pose_variant='place_station_01'):
    """Apply only to Close, inside the live Isaac process before scene composition."""
    if pose_variant not in POSE_VARIANTS:
        raise ValueError(f'Unknown Close pinch pose variant: {pose_variant}')
    stage_module = import_module('c1_110_stage')
    owner = import_module('held_plate_close').Expert
    compose = stage_module.make_layer
    original_both = owner.both
    source = Path(root) / 'batches' / 'left_side_place_160_v8'
    with patch.object(sys, 'path', [str(source), *sys.path]):
        side = import_module('c1_side_place_preview')
    if Path(side.__file__).resolve() != (source / 'c1_side_place_preview.py').resolve(strict=True):
        raise RuntimeError('Unexpected Place geometry implementation for Close calibration')

    def compose_calibrated(*args, **kwargs):
        path = compose(*args, **kwargs)
        configure_close_stage(path)
        return path

    def both(env, hand, part):
        if hand == 'left' and part == env.plate:
            return paired(opposite_side_contacts(env))
        return original_both(env, hand, part)

    with ExitStack() as stack:
        stack.enter_context(patch.object(stage_module, 'make_layer', compose_calibrated))
        stack.enter_context(patch.object(owner, 'both', both))
        stack.enter_context(patch.object(owner, 'reset_grasp', lambda env: reset_supported_pinch(env, side, pose_variant)))
        yield
