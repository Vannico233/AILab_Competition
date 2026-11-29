"""Recover an early left-jaw opening with the plate supported by the holder."""

import numpy as np
from scipy.spatial.transform import Rotation

from c1_left_place_expert import seed_left_pose
from c1_place_expert import gripper_contacts, measured_pose
from c1_side_place_preview import PINCH_TARGET_RAD, build_mesh_guard, mesh_clearance_m
from c1_side_place_hold_recovery import track_open_wrist


# Leave clearance above the raised rail even with the near knuckle closed.
_REGRASP_IN_TCP = (.0461, 0., -.0305)
_CLOSE_DEPTH_LIMIT = .00014
_PAD_CONTACT_GAP = .00030


def _move_open_wrist(expert, goal, *, precision=False):
    e = expert.e
    seed = seed_left_pose(e, expert.fk, goal, expert.plan["seed"])
    e.approach_door("left", goal, seed=seed, tol=.0008 if precision else .0011, rot_tol=.012)
    if precision:
        track_open_wrist(e, goal, expert.Miss, position_tolerance=.00011, angle_tolerance_deg=.065)


def _pad_guards(e):
    guard = getattr(e, "place_mesh_guard", None)
    if guard is None:
        guard = e.place_mesh_guard = build_mesh_guard(e)
    meshes, hulls = guard
    pads = [([mesh for mesh in meshes if mesh[0].endswith(f"left_gripper_{side}_finger_link")], hulls)
            for side in ("l", "r")]
    if any(not shapes for shapes, _ in pads):
        raise RuntimeError("Release recovery requires both visible finger meshes")
    return guard, pads


def _close_over_bed(expert, bed_height, reference):
    e = expert.e
    guard, pads = _pad_guards(e)
    jaw = e.dof("left_gripper_joint")
    e.record({"op": "gripper", "hand": "left", "state": "close"})
    stop = min(PINCH_TARGET_RAD, .7545)
    targets = [*np.arange(.08, .69, .055), .69, .71, .73, .74,
               *np.arange(.744, stop, .00075), stop]
    for target in targets:
        e.dc.set_dof_position_target(jaw, float(target))
        e.ticks(10)
        supported = e.world(e.plate)
        if not expert.foot_support(supported, bed_height):
            raise expert.Miss("The plate lost holder support during the exterior re-close")
        if np.linalg.norm(supported[:3, 3] - reference[:3, 3]) > .0012:
            raise expert.Miss("The re-close moved the supported plate more than 1.2 mm")

        depth, _ = mesh_clearance_m(e, guard)
        if depth > _CLOSE_DEPTH_LIMIT:
            break
        gaps = [mesh_clearance_m(e, pad)[0] for pad in pads]
        if min(gaps) >= -_PAD_CONTACT_GAP and e.both("left", e.plate):
            close_pose = expert.stable_grasp(24, translation=.001)
            depth, _ = mesh_clearance_m(e, guard)
            if depth <= _CLOSE_DEPTH_LIMIT:
                return float(target), close_pose
            break

    raise expert.Miss(f"Could not regain a secure exterior side pinch within the visible clearance: "
                      f"jaw {expert.gripper_angle():.4f} rad, overlap {depth * 1000:.3f} mm")


def release_after_landing(self, seat, rotation, along, side, plate):
    """Open early, then recover the original outside pinch in the holder."""
    e = self.e
    disturbance = self.plan["recovery"]
    bed_height = float(seat[2])
    prior_support = self.foot_support(plate, bed_height)
    if not prior_support or not e.both("left", e.plate):
        raise self.Miss("The early-release probe requires a held plate on the holder bed")

    # Hold the wrist's realized pose before removing the jaw load.
    for joint in self.joints:
        e.dc.set_dof_position_target(joint, float(e.dc.get_dof_position(joint)))
    self.fault_begin("release", seat, rotation)
    e.mark("Injected / open the left gripper before verifying the supported placement")
    e.carry = False
    e.grip("left", False)
    opened = e.world(e.plate).copy()
    opening = self.gripper_angle()
    support = self.foot_support(opened, bed_height)
    if opening >= .05 or e.both("left", e.plate) or not support:
        raise self.Miss("The early opening did not release the plate on the holder bed")
    if np.linalg.norm(opened[:3, 3] - plate[:3, 3]) > .0012:
        raise self.Miss("The plate moved more than 1.2 mm during the supported early opening")
    self.fault_observed(seat, rotation, jaw_open_rad=opening, released_bed_contacts=support,
                        pre_release_bed_contacts=prior_support, release_verified=True)

    e.mark("Recovery / retract the open gripper along the same side of the holder")
    open_wrist = e.tcp("left").copy()
    direction = open_wrist[:3, 0].copy()
    direction[2] = 0.
    direction /= np.linalg.norm(direction)
    travel = .015 + disturbance["sign"] * disturbance["offset_m"]
    clear = open_wrist.copy()
    clear[:3, 3] -= travel * direction
    _move_open_wrist(self, clear)
    measured_travel = float((open_wrist[:3, 3] - e.tcp("left")[:3, 3]) @ direction)
    if measured_travel < travel - .001 or not self.foot_support(e.world(e.plate), bed_height):
        raise self.Miss("The open gripper did not retract clear while the plate remained supported")

    e.mark("Recovery / re-align the open side pads with the supported plate")
    settled = e.world(e.plate).copy()
    plate_in_tcp = self.transform(_REGRASP_IN_TCP, Rotation.from_euler("z", -90., degrees=True))
    goal = settled @ np.linalg.inv(plate_in_tcp)
    pregrasp = goal.copy()
    pregrasp[:3, 3] -= travel * goal[:3, 0]
    _move_open_wrist(self, pregrasp)
    _move_open_wrist(self, goal, precision=True)
    if self.gripper_angle() >= .05 or not self.foot_support(e.world(e.plate), bed_height):
        raise self.Miss("The open pads did not reach the supported exterior regrasp pose")

    e.mark("Recovery / close on the same exterior sidewalls while the holder supports the plate")
    target, relative = _close_over_bed(self, bed_height, settled)
    recovered = e.world(e.plate).copy()
    support = self.foot_support(recovered, bed_height)
    if not support or not e.both("left", e.plate):
        raise self.Miss("The recovered plate did not retain paired contacts on the holder bed")
    e.place_touch_preload = target
    e.carry = True
    self.last_guide_target = np.array([e.dc.get_dof_position(joint) for joint in self.joints])
    self.result["recovery"].update(
        regrasp_verified=True, regrasp_plate_world=measured_pose(recovered),
        regrasp_plate_in_tcp=measured_pose(relative), regrasp_bed_contacts=support,
        regrasp_side_contacts=gripper_contacts(e, "left"),
        regrasp_jaw_rad=self.gripper_angle(), regrasp_jaw_target_rad=target,
        open_wrist_retraction_m=measured_travel,
    )
    return recovered


def validate_release(self):
    """Require a measured release and regrasp even for an already centered plate."""
    recovery = self.result["recovery"]
    if (not recovery.get("release_verified") or not recovery.get("regrasp_verified")
            or not recovery.get("released_bed_contacts") or not recovery.get("regrasp_bed_contacts")
            or not recovery.get("regrasp_side_contacts")):
        raise self.Miss("The release recovery lacks measured opening or supported side regrasp evidence")
