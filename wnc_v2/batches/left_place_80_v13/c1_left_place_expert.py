"""Physically execute C1 Place using the left hand and the fixed E wrist view."""

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from c1_place_expert import (BED, NEST, TOP, Place, annotate_turns, contact_pairs, failure,
                             gripper_contacts, holder_geometry, measured_pose, rotation_error, write_result)


E_JOINT_DEG = [8.92511664, -23.53379711, -61.55310976, 97.76112279,
               58.55915294, 36.71972475, -83.42169980]
# Displacement from the supported reset to the loaded left-hand pinch,
# measured in the unperturbed C1 nominal run with the same E setup.
NOMINAL_PINCH_SETTLE_M = np.array([.00485525, -.00077732, .00103749])
INSTRUCTION = (
    "With the right wrist camera held fixed, use the left hand to place the deep-well plate on the "
    "table, adjust its position into the holder, release it, and withdraw. If the plate is misplaced, "
    "contacted the holder too early, or was dropped, recover with the left hand."
)


class ObservedContact(Exception):
    """Interrupt a slow descent on the first requested physical contact."""


def seed_left_pose(e, fk, goal, seed):
    """Find a nearby joint branch for a six-dimensional initialization target."""
    chain = e.chains["left"]
    current = np.array([e.dc.get_dof_position(e.dof(f"left_arm_joint{i}")) for i in range(1, 8)])
    base = e.link("left_arm_base_link")
    tool = np.linalg.solve(base @ fk(chain, current), e.tcp("left"))
    target = np.linalg.solve(base, goal)
    orientation = Rotation.from_matrix(target[:3, :3])
    low, high = np.asarray([limit for _, axis, limit in chain if axis is not None]).T

    def error(values):
        actual = fk(chain, values) @ tool
        xyz = actual[:3, 3] - target[:3, 3]
        rpy = (orientation.inv() * Rotation.from_matrix(actual[:3, :3])).as_rotvec()
        return np.r_[xyz, .25 * rpy, .00035 * (values - current)]

    random = np.random.default_rng(seed)
    starts = [current, *(current + random.normal(0., .20, (5, 7)))]
    fits = [least_squares(error, np.clip(q, low + .0001, high - .0001),
                          bounds=(low, high), max_nfev=100) for q in starts]
    return min(fits, key=lambda fit: fit.cost).x


class LeftPlace(Place):
    def __init__(self, e, plan, result, miss, pose, transform, history_type, fk):
        super().__init__(e, plan, result, miss, pose, transform, history_type)
        self.fk = fk
        self.joints = [e.dof(f"left_arm_joint{i}") for i in range(1, 8)]
        self.limits = np.asarray([limit for _, axis, limit in e.chains["left"] if axis is not None])
        self.camera_path = e.index["R1", "right_wrist_camera_link"] + "/SftCamera"
        self.camera_reference = None
        self.max_camera_shift = 0.
        self.max_camera_turn = 0.
        self.snap = e.snapshot

    def record(self, action):
        if not self.recording:
            return
        e = self.e
        if action.get("hand", "left") != "left":
            raise RuntimeError("Place decisions must exclusively control the left arm")
        count = len(e.decisions)
        self.original_record(action)
        if len(e.decisions) != count + 1:
            raise RuntimeError("An action was executed without a Place observation")
        e.decisions[-1][1]["task"] = INSTRUCTION
        e.actions[-1]["context"]["task"] = INSTRUCTION
        self.flags.append(not self.injected)

    def snapshot(self):
        self.snap()
        if self.camera_reference is not None:
            self.check_fixed_camera()

    def check_fixed_camera(self):
        e = self.e
        frame = e.world(self.camera_path)
        shift = float(np.linalg.norm(frame[:3, 3] - self.camera_reference[:3, 3]))
        angle = math.degrees(rotation_error(Rotation.from_matrix(self.camera_reference[:3, :3]), frame))
        self.max_camera_shift = max(self.max_camera_shift, shift)
        self.max_camera_turn = max(self.max_camera_turn, angle)
        if shift > .002 or angle > .25 or gripper_contacts(e, "right"):
            raise self.Miss(f"Fixed right wrist moved or touched the plate: {shift:.4f} m / {angle:.2f} deg")

    def stable_grasp(self, ticks, reference=None, translation=.0035):
        e = self.e
        for _ in range(ticks):
            e.ticks(1)
            if not e.both("left", e.plate):
                raise self.Miss(f"Left gripper lost paired contact in {e.phase}")
            relative = np.linalg.solve(e.tcp("left"), e.world(e.plate))
            if reference is None:
                reference = relative
            shift = np.linalg.norm(relative[:3, 3] - reference[:3, 3])
            twist = math.degrees(rotation_error(Rotation.from_matrix(reference[:3, :3]), relative))
            if shift > translation or twist > 5.:
                raise self.Miss(f"Left grip shifted {shift:.4f} m / {twist:.2f} deg in {e.phase}")
        return reference

    def start(self):
        e = self.e
        e.wrist = "left"
        e.active = False
        e.mark("Reset / park the right arm at the approved fixed E viewpoint")
        e.posture({f"right_arm_joint{i}": value for i, value in enumerate(np.deg2rad(E_JOINT_DEG), 1)})
        e.grip("right", True)
        goal_right = np.deg2rad(E_JOINT_DEG)
        actual_right = np.array([e.dc.get_dof_position(e.dof(f"right_arm_joint{i}")) for i in range(1, 8)])
        if max(abs(actual_right - goal_right)) > .04:
            raise self.Miss("The right arm did not converge to the approved E configuration")
        self.camera_reference = e.world(self.camera_path).copy()

        sampled_hold = self.plan["group"] == "hold_pose"
        changes = self.plan["changes"]
        if sampled_hold:
            e.mark("Reset / carry to the reachable left wrist randomization anchor")
            seat, _ = holder_geometry(e)
            plate = e.world(e.plate)
            # A short move away from the calibrated initial grasp preserves
            # the left camera's clearance from the torso and inner arm.
            anchor = .82 * plate[:3, 3] + .18 * (seat + [.105, .135, .145])
            self.move_plate(anchor, Rotation.from_matrix(plate[:3, :3]),
                            tol=.010, rot_tol=.065)
            self.stable_grasp(16, translation=.005)
        nominal = e.tcp("left").copy()
        target = nominal.copy()
        if sampled_hold:
            e.mark("Reset / perturb six dimensions of the physically held left wrist")
            target[:3, 3] += changes["tcp_delta_world_m"]
            target[:3, :3] = nominal[:3, :3] @ Rotation.from_euler(
                "xyz", changes["tcp_delta_local_deg"], degrees=True
            ).as_matrix()
            commanded = target.copy()
            requested = target[:3, 3] - nominal[:3, 3]
            for _ in range(3):
                seed = seed_left_pose(e, self.fk, commanded, self.plan["seed"])
                try:
                    e.approach_door("left", commanded, seed=seed, tol=.0095, rot_tol=.064)
                except self.Miss as error:
                    if not str(error).startswith("left servo missed"):
                        raise
                actual = e.tcp("left")[:3, 3]
                if (actual - nominal[:3, 3]) @ requested >= .42 * (requested @ requested):
                    break
                commanded[:3, 3] += np.clip(target[:3, 3] - actual, -.004, .004)
            e.check_fingers()
        self.stable_grasp(32, translation=.005)
        self.check_fixed_camera()
        tcp = e.tcp("left")
        plate = e.world(e.plate)
        relative = np.linalg.solve(tcp, plate)
        pos_error = float(np.linalg.norm(target[:3, 3] - tcp[:3, 3]))
        rot_error = math.degrees(rotation_error(Rotation.from_matrix(target[:3, :3]), tcp))
        base = e.link("base_link")
        initial = {
            "left_grasp_verified": bool(e.both("left", e.plate)),
            "left_grasp_contacts": gripper_contacts(e, "left"),
            "base_pose_world": measured_pose(base),
            "station_xy_m_yaw_deg": [*base[:2, 3], math.degrees(math.atan2(base[1, 0], base[0, 0]))],
            "left_tcp_world": measured_pose(tcp),
            "left_tcp_target_world": measured_pose(target),
            "left_tcp_actual_delta_world_m": (tcp[:3, 3] - nominal[:3, 3]).tolist(),
            "left_tcp_actual_delta_local_rpy_deg": Rotation.from_matrix(
                nominal[:3, :3].T @ tcp[:3, :3]
            ).as_euler("xyz", degrees=True).tolist(),
            "left_tcp_target_error_m": pos_error,
            "left_tcp_target_error_deg": rot_error,
            "plate_world": measured_pose(plate),
            "plate_pose_left_tcp": measured_pose(relative),
        }
        if hasattr(e, "place_nominal_grasp"):
            delta = relative[:3, 3] - e.place_nominal_grasp[:3, 3]
            initial["plate_delta_left_tcp_m"] = delta.tolist()
            if self.plan["group"] == "grasp_offset":
                expected = e.place_requested_delta
                axis = expected / np.linalg.norm(expected)
                realized = delta - NOMINAL_PINCH_SETTLE_M
                projected = float(realized @ axis)
                initial["calibrated_plate_delta_left_tcp_m"] = realized.tolist()
                initial["observed_grasp_offset_m"] = projected
                if projected < max(.001, .24 * np.linalg.norm(expected)):
                    self.result["initial"] = initial
                    raise self.Miss(f"Left grasp offset did not survive the preload: {projected:.4f} m")
        self.result["initial"] = initial
        if sampled_hold:
            xyz = np.asarray(initial["left_tcp_actual_delta_world_m"])
            rpy = np.asarray(initial["left_tcp_actual_delta_local_rpy_deg"])
            requested_xyz = np.asarray(changes["tcp_delta_world_m"])
            requested_rpy = np.asarray(changes["tcp_delta_local_deg"])
            position_fraction = float(xyz @ requested_xyz / (requested_xyz @ requested_xyz))
            rotation_fraction = float(rpy @ requested_rpy / (requested_rpy @ requested_rpy))
            initial["left_tcp_sample_agreement"] = {"translation": position_fraction, "rotation": rotation_fraction}
            if (pos_error > .010 or rot_error > 3.7 or not .35 <= position_fraction <= 1.85
                    or not .35 <= rotation_fraction <= 1.85
                    or np.linalg.norm(xyz) < max(.0015, .30 * np.linalg.norm(requested_xyz))
                    or np.linalg.norm(rpy) < max(.25, .30 * np.linalg.norm(requested_rpy))):
                raise self.Miss(f"Measured left wrist perturbation outside the sampling bounds: "
                                f"{pos_error:.4f} m / {rot_error:.2f} deg; "
                                f"translation {position_fraction:.2f}, rotation {rotation_fraction:.2f}")

        e.start_tick = e.tick
        e.actions.clear()
        e.decisions.clear()
        e.frames.clear()
        e.labels.clear()
        e.times.clear()
        e.previous = None
        e.history = self.history_type()
        e.drift = e.turn = 0.
        e.anchor = e.base_rules._at()
        e.max_base_xy = e.max_base_yaw = 0.
        cache = e.G.XformCache()
        e.initial_fixed = np.stack([np.asarray(cache.GetLocalToWorldTransform(e.prims[k])).T
                                    for k in e.fixed_indices])
        e.carry = True
        e.active = True
        e.mark("Place / start with a verified left-side pinch and the E camera fixed")
        self.recording = True
        e.snapshot()

    def move_plate(self, target, orientation, *, seed=None, tol=.006, rot_tol=.05):
        e = self.e
        e._carry_check()
        plate = e.world(e.plate)
        goal = self.transform(target, orientation) @ np.linalg.solve(plate, e.tcp("left"))
        e.approach_door("left", goal, seed=seed, tol=tol, rot_tol=rot_tol)
        e._carry_check()

    def lift(self, height, *, tol=.008):
        goal = self.e.tcp("left").copy()
        goal[2, 3] += height
        self.e.approach_door("left", goal, tol=tol, rot_tol=.075)

    def descend_to_contact(self, target, orientation, probe):
        e = self.e
        seen = []
        original = e.ticks

        def until_contact(count):
            for _ in range(count):
                original(1)
                contacts = probe()
                if contacts:
                    seen.extend(contacts)
                    raise ObservedContact

        try:
            with patch.object(e, "ticks", new=until_contact):
                self.move_plate(target, orientation, tol=.0015, rot_tol=.032)
        except ObservedContact:
            for joint in self.joints:
                e.dc.set_dof_position_target(joint, float(e.dc.get_dof_position(joint)))
        if not seen:
            raise self.Miss(f"No physical plate contact observed in {e.phase}")
        return seen

    def laydown(self, seat, orientation, height, setting):
        e = self.e
        dropped = setting is not None
        offset = setting["offset_xy_m"] if dropped else (.126, .226)
        target = np.r_[seat[:2] + offset, height]
        wrist_side = np.linalg.solve(e.world(e.plate), e.tcp("left"))[1, 3]
        tilt = np.sign(wrist_side) * (12. if dropped else 16.)
        tilted = orientation * Rotation.from_euler("x", tilt, degrees=True)

        e.mark("Left hand / carry the plate above the bare tabletop")
        self.move_plate(target + [0., 0., .115], orientation, tol=.010, rot_tol=.065)
        if dropped:
            self.fault_begin("release", seat, orientation)
            e.mark("Injected / open the left grasp above the table before support")
            lowest_edge_offset = .0635 * math.sin(math.radians(abs(tilt)))
            self.move_plate(target + [0., 0., float(setting["release_height_m"]) + lowest_edge_offset], tilted,
                            tol=.008, rot_tol=.064)
            if contact_pairs(e, e.plate, TOP) or contact_pairs(e, e.plate, NEST):
                raise self.Miss("Early release began with the plate already supported")
            before = float(e.world(e.plate)[2, 3])
        else:
            e.mark("Left hand / lower until the plate touches the tabletop")
            self.move_plate(target + [0., 0., .055], tilted, tol=.007, rot_tol=.058)
            self.descend_to_contact(target + [0., 0., .009], tilted,
                                    lambda: contact_pairs(e, e.plate, TOP))
            e.mark("Left hand / release the tabletop-supported plate")

        e.carry = False
        e.grip("left", False)
        e.ticks(55)
        actual = e.world(e.plate)
        support = contact_pairs(e, e.plate, TOP)
        error = float(np.linalg.norm(actual[:2, 3] - target[:2]))
        angle = math.degrees(math.acos(float(np.clip(actual[2, 2], -1., 1.))))
        if not support or abs(actual[2, 3] - height) > .003 or angle > 6. or error > .045:
            raise self.Miss(f"Plate did not settle on the bare tabletop: XY {error:.4f}, Z {actual[2, 3]:.4f}, "
                            f"tilt {angle:.2f} deg, support {len(support)}")
        self.result["tabletop_laydown"] = {
            "support_contacts": support, "plate_world": measured_pose(actual), "staging_xy_error_m": error,
            "released_from_supported_edge": not dropped,
        }
        if dropped:
            drop = float(before - actual[2, 3])
            if drop < .005 or gripper_contacts(e, "left"):
                raise self.Miss(f"No actual premature drop and fully open left hand: {drop:.4f} m")
            self.fault_observed(seat, orientation, drop_m=drop, tabletop_contacts=support)

        goal = e.tcp("left").copy()
        horizontal = goal[:2, 0] / max(.3, np.linalg.norm(goal[:2, 0]))
        goal[:2, 3] -= .045 * horizontal
        goal[2, 3] += .025
        e.mark("Left hand / withdraw from the supported plate")
        e.approach_door("left", goal, tol=.009, rot_tol=.085)
        if gripper_contacts(e, "left"):
            raise self.Miss("Left hand did not disengage the plate after tabletop release")

    def pregrasp_seed(self, plate):
        e = self.e
        chain = e.chains["left"]
        actual = np.array([e.dc.get_dof_position(joint) for joint in self.joints])
        base = e.link("left_arm_base_link")
        flange = np.linalg.solve(base @ self.fk(chain, actual), e.tcp("left"))
        yaw_axis = plate[:3, 0].copy()
        low, high = self.limits.T.copy()
        low += .04
        high -= .04
        random = np.random.default_rng(self.plan["seed"])
        choices = []
        if yaw_axis[0] > 0.:
            yaw_axis *= -1.
        for jaw in (yaw_axis, -yaw_axis):
            target = self.pose(plate[:3, 3] + [0., 0., .115], [0., 0., -1.], jaw)
            local = np.linalg.solve(base, target)
            rotation = Rotation.from_matrix(local[:3, :3])

            def residual(q):
                predicted = self.fk(chain, q) @ flange
                angle = (rotation.inv() * Rotation.from_matrix(predicted[:3, :3])).as_rotvec()
                return np.r_[predicted[:3, 3] - local[:3, 3], .24 * angle, .0014 * (q - actual)]

            seeds = [np.array([-.40434, -1.21683, 1.45486, -2.34001, .51237, .51563, 1.41820]), actual,
                     *random.uniform(low, high, (4, 7))]
            for guess in seeds:
                match = least_squares(residual, np.clip(guess, low + 1e-5, high - 1e-5),
                                      bounds=(low, high), max_nfev=65)
                cost = match.cost + (.00006 if jaw[0] > 0. else 0.)
                choices.append((cost, target, jaw, match.x))
                if np.linalg.norm(match.fun[:6]) < .0015:
                    break
        _, target, jaw, seed = min(choices, key=lambda choice: choice[0])
        return target, jaw, seed

    def regrasp_from_table(self, height):
        e = self.e
        e.mark("Left hand / regrasp the tabletop plate from above for the fine adjustment")
        plate = e.world(e.plate)
        target, jaw, seed = self.pregrasp_seed(plate)
        e.approach_door("left", target, seed=seed, tol=.006, rot_tol=.075)
        for clearance in (.088, .068, .053):
            target = self.pose(e.world(e.plate)[:3, 3] + [0., 0., clearance], [0., 0., -1.], jaw)
            e.approach_door("left", target, tol=.004, rot_tol=.06)

        e.record({"op": "gripper", "hand": "left", "state": "close"})
        joint = e.dof("left_gripper_joint")
        for value in np.linspace(.025, 1.03, 50):
            e.dc.set_dof_position_target(joint, float(value))
            e.ticks(8)
            if e.both("left", e.plate):
                e.dc.set_dof_position_target(joint, float(max(.99, value)))
                e.ticks(36)
                if e.both("left", e.plate):
                    break
        else:
            raise self.Miss("Left top regrasp did not make contact on both exterior walls")
        unloaded = self.stable_grasp(24)
        e.carry = True
        e.missed_ticks = 0
        origin = e.tcp("left").copy()
        loaded = None
        pickup = self.result["tabletop_laydown"]["pickup"] = []
        for clearance in (.009, .020, .034, .056, .082):
            target = origin.copy()
            target[2, 3] += clearance
            e.approach_door("left", target, tol=.008, rot_tol=.075)
            plate, tcp = e.world(e.plate), e.tcp("left")
            actual_lift = float(plate[2, 3] - height)
            wrist_lift = float(tcp[2, 3] - origin[2, 3])
            displacement = np.linalg.solve(tcp, plate)[:3, 3] - unloaded[:3, 3]
            pickup.append({"commanded_m": clearance, "wrist_lift_m": wrist_lift, "plate_lift_m": actual_lift,
                           "grasp_settle_tcp_m": displacement.tolist(), "already_loaded": loaded is not None})
            if loaded is not None:
                self.stable_grasp(8, loaded)
                continue
            # While the table is still carrying some of the weight, allow a
            # brief seating shift along the closing wrist's approach axis.
            # Paired pads and low lateral drift are required throughout.
            self.stable_grasp(8, unloaded, translation=.011)
            plate, tcp = e.world(e.plate), e.tcp("left")
            relative = np.linalg.solve(tcp, plate)
            if np.linalg.norm(relative[1:3, 3] - unloaded[1:3, 3]) > .004:
                raise self.Miss("Left regrasp shifted laterally during load transfer")
            actual_lift = float(plate[2, 3] - height)
            if actual_lift > .009 and not contact_pairs(e, e.plate, TOP):
                loaded = self.stable_grasp(12, relative)
            elif wrist_lift > .026:
                raise self.Miss("Left wrist rose without lifting the plate from the tabletop")
        if loaded is None or actual_lift < .055 or contact_pairs(e, e.plate, TOP):
            raise self.Miss("Left regrasp never established a stable loaded hold off the table")
        self.stable_grasp(24, loaded)
        self.result["tabletop_laydown"]["left_regrasp_lift_m"] = actual_lift

    def wrong_attempt(self, seat, orientation, setting):
        e = self.e
        kind = setting["kind"]
        offset = np.asarray(setting.get("offset_xy_m", (0., 0.)))
        yaw = float(setting.get("yaw_deg", 0.))
        wrong = Rotation.from_euler("z", yaw, degrees=True) * orientation
        target = seat + np.r_[offset, 0.]
        self.fault_begin(kind, seat, orientation)
        e.mark("Injected / left hand approaches the holder with a misplaced pose")
        self.move_plate(target + [0., 0., .042], wrong, tol=.003, rot_tol=.037)
        observed = self.measured_fault(seat, orientation)
        if kind in ("lateral", "rim") and np.dot(observed["plate_offset_to_holder_m"][:2], offset) < .007 * np.linalg.norm(offset):
            raise self.Miss("The left-held plate did not realize the requested lateral error")
        if kind == "yaw" and observed["plate_rpy_from_target_deg"][-1] * np.sign(yaw) < 4.:
            raise self.Miss("The left-held plate did not realize the requested yaw error")
        extra = {}
        if kind == "rim":
            e.mark("Injected / descend off-center until actual rim contact")
            extra["rim_contacts"] = self.descend_to_contact(
                target + [0., 0., float(setting.get("clearance_m", .0006))], wrong, self.rim_contacts
            )
        self.fault_observed(seat, orientation, **extra)
        e.mark("Recovery / left hand lifts clear before realigning")
        self.lift(.056)
        e._carry_check()
        if kind == "rim" and self.rim_contacts():
            raise self.Miss("Left recovery did not disengage the holder rim")

    def settle_into_holder(self, seat, orientation):
        e = self.e
        command = np.array([e.dc.get_dof_position(joint) for joint in self.joints])
        e.mark("Left hand / guide the aligned plate into the holder")
        for clearance in (.017, .009, .004, .0012, .0006):
            goal = self.transform(seat + [0., 0., clearance], orientation)
            tcp_goal = goal @ np.linalg.solve(e.world(e.plate), e.tcp("left"))
            local = np.linalg.solve(e.link("base_link"), tcp_goal)
            e.record({"op": "move_tcp", "hand": "left", "xyz": local[:3, 3].round(5).tolist(),
                      "quat_xyzw": Rotation.from_matrix(local[:3, :3]).as_quat().round(5).tolist()})
            stable = 0
            for _ in range(230):
                e._carry_check()
                plate = e.world(e.plate)
                delta = goal[:3, 3] - plate[:3, 3]
                turn = Rotation.from_matrix(goal[:3, :3] @ plate[:3, :3].T).as_rotvec()
                xy_tol = .0012 if clearance < .006 else .0008
                close = max(abs(delta[:2])) < xy_tol and abs(delta[2]) < .00125 and max(abs(turn)) < .022
                stable = stable + 1 if close else 0
                if stable >= 6:
                    break
                links = [e.world(f"/World/R1/left_arm_link{i}") for i in range(1, 8)]
                axes = np.stack([m[:3, 2] / np.linalg.norm(m[:3, 2]) for m in links])
                origins = np.stack([m[:3, 3] for m in links])
                jac = np.vstack((np.cross(axes, plate[:3, 3] - origins).T, .22 * axes.T))
                motion = np.r_[np.clip(delta, -.002, .002), .22 * np.clip(turn, -.012, .012)]
                change = jac.T @ np.linalg.solve(jac @ jac.T + .0003 * np.eye(6), motion)
                current = np.array([e.dc.get_dof_position(joint) for joint in self.joints])
                command = current + np.clip(command - current, -.07, .07) + .58 * np.clip(change, -.017, .017)
                command = np.clip(command, self.limits[:, 0] + 1e-4, self.limits[:, 1] - 1e-4)
                for joint, value in zip(self.joints, command):
                    e.dc.set_dof_position_target(joint, float(value))
                e.ticks(4)
            else:
                raise self.Miss(f"Left seating servo stalled at {clearance:.4f} m: {delta.round(5).tolist()}")

        e.mark("Left hand / release the seated plate and retract")
        e.carry = False
        e.grip("left", False)
        self.lift(.107)
        e.ticks(65)
        before = e.world(e.plate)[:3, 3].copy()
        e.ticks(65)
        plate = e.world(e.plate)
        pos = plate[:3, 3]
        xy = float(np.linalg.norm(pos[:2] - seat[:2]))
        z = float(abs(pos[2] - seat[2]))
        drift = float(np.linalg.norm(before - pos))
        yaw = self.measured_fault(seat, orientation)["plate_rpy_from_target_deg"][-1]
        tilt = math.degrees(math.acos(float(np.clip(plate[2, 2], -1., 1.))))
        support = contact_pairs(e, e.plate, BED)
        clearance = min(float(np.linalg.norm(e.tcp(hand)[:3, 3] - pos)) for hand in ("left", "right"))
        self.result.update(xy_error_m=xy, height_error_m=z, clearance_m=clearance, stability_drift_m=drift,
                           yaw_error_deg=yaw, tilt_deg=tilt, holder_support_contacts=support,
                           plate_final_world=measured_pose(plate))
        if (xy > .005 or z > .002 or drift > .002 or clearance < .095 or abs(yaw) > 8. or tilt > 3.
                or not support or any(gripper_contacts(e, hand) for hand in ("left", "right"))):
            raise self.Miss(f"Left final seat failed: XY {xy:.4f}, Z {z:.4f}, clearance {clearance:.4f}, "
                            f"drift {drift:.4f}, yaw {yaw:.2f}, tilt {tilt:.2f}, contacts {len(support)}")

    def execute(self):
        e = self.e
        self.start()
        seat, orientation = holder_geometry(e)
        current = Rotation.from_matrix(e.world(e.plate)[:3, :3])
        alternate = Rotation.from_euler("z", 180., degrees=True) * orientation
        if (current.inv() * alternate).magnitude() < (current.inv() * orientation).magnitude():
            orientation = alternate
        table = e.world(TOP)
        height = float(table[2, 3] + .5 * np.linalg.norm(table[:3, 2]))
        setting = self.plan.get("recovery")
        kind = setting["kind"] if setting else None
        self.laydown(seat, orientation, height, setting if kind == "release" else None)
        self.regrasp_from_table(height)
        if kind == "release":
            self.result["recovery"].update(regrasp_verified=True,
                                           regrasp_lift_m=self.result["tabletop_laydown"]["left_regrasp_lift_m"])
        e.mark("Left hand / lift clear of the fixture before aligning above it")
        self.move_plate(e.world(e.plate)[:3, 3] + [0., 0., .030], orientation)
        self.move_plate(seat + [0., 0., .105], orientation)
        if kind in ("lateral", "yaw", "rim"):
            self.wrong_attempt(seat, orientation, setting)
        e.mark("Left hand / make the final centered approach")
        self.move_plate(seat + [0., 0., .050], orientation)
        self.settle_into_holder(seat, orientation)
        self.check_fixed_camera()
        self.result["right_wrist_fixed"] = {
            "view": "E", "camera_prim": self.camera_path, "initial_world": measured_pose(self.camera_reference),
            "max_translation_m": self.max_camera_shift, "max_rotation_deg": self.max_camera_turn,
        }
        self.result["max_base_drift_m"] = float(e.max_base_xy)
        self.result["max_base_yaw_deg"] = float(e.max_base_yaw)
        if e.max_base_xy > .0015 or e.max_base_yaw > .12:
            raise self.Miss("Base moved during the stationary left-hand Place")
        if kind:
            self.result["recovery"]["success"] = True
        e.record({"op": "done"})
        e.mark("Passed / verified left-only Place and fixed right wrist observation")
        e.snapshot()
        self.result["passed"] = True


def run(app, case, plan):
    """Start from the frozen physical left grasp, skipping the air handoff."""
    from env.env import ENV, ROOT, TASK_CONFIG

    sys.path[:0] = [str(ROOT / "experts/implementation"), str(ENV / "controller")]
    from agent_loop.history import EpisodeHistory
    from env.controller.simulator_core import Miss, fk, pose, transform
    from experts import collect, handoff
    from outside_wall_transfer import OutsideTransfer

    output = Path(case).resolve()
    result = {"task": "place", "group": plan["group"], "seed": plan["seed"], "active_hand": "left",
              "passed": False}

    def policy(e):
        expert = LeftPlace(e, plan, result, Miss, pose, transform, EpisodeHistory, fk)
        e.record = expert.record
        e.snapshot = expert.snapshot
        try:
            expert.execute()
        except Miss as error:
            failure(output, result, error, phase=e.phase, decisions=len(e.decisions))
            return result
        try:
            collect.finish(e, output, result)
            annotate_turns(output, expert.flags)
            result["unsupervised_steps"] = [index for index, supervised in enumerate(expert.flags) if not supervised]
            result["supervised_decisions"] = sum(expert.flags)
            write_result(output, result)
        except Exception as error:
            failure(output, result, error, phase=e.phase, decisions=len(e.decisions), export=True)
        return result

    original = OutsideTransfer.reset_plate_pose

    def varied_pose(e):
        axes, center = original(e)
        changes = plan["changes"]
        translation = np.asarray(changes.get("plate_delta_tcp_m", (0., 0., 0.)), dtype=float)
        tcp = e.tcp("left")
        e.place_nominal_grasp = np.linalg.solve(tcp, transform(center, Rotation.from_matrix(axes)))
        delta_world = tcp[:3, :3] @ translation
        e.place_requested_delta = tcp[:3, :3].T @ delta_world
        yaw = float(changes.get("plate_yaw_deg", 0.))
        axes = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ axes
        return axes, center + delta_world

    def station_context(raw):
        data = json.loads(raw)
        for key in ("robot_world_x_m", "robot_world_y_m"):
            data["changes"].setdefault(key, 0.)
        return data

    try:
        with patch.object(OutsideTransfer, "reset_plate_pose", new=varied_pose), patch.object(
            handoff, "json", new=SimpleNamespace(loads=station_context)
        ):
            return handoff.run(app, list(TASK_CONFIG).index("handoff"), output, policy=policy)
    except Miss as error:
        failure(output, result, error, phase="Reset / establish the physical left-side pinch", decisions=0)
        return result
