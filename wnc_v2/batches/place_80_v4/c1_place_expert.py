"""Place-only C1 demonstrations using the frozen R1 transfer and seat controller."""

import json
import math
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation


INSTRUCTION = (
    "Use the right hand to place the deep-well plate into the table holder. Align the plate, "
    "lower it into the holder, release it, and withdraw. Recover from misalignment or a dropped plate "
    "on the table before finishing."
)
BED = "/World/Table/Nest/Seat/Bed"
NEST = "/World/Table/Nest"
TOP = "/World/Table/Top"
SEATING_SEED = [0.278, 0.938, -1.212, 1.428, -0.410, 0.620, -1.158]


def measured_pose(matrix):
    return {
        "xyz_m": matrix[:3, 3].tolist(),
        "quat_xyzw": Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist(),
    }


def contact_pairs(e, source, target):
    return sorted(
        pair for pair in e.contact
        if any(p == source or p.startswith(source + "/") for p in pair)
        and any(p == target or p.startswith(target + "/") for p in pair)
    )


def gripper_contacts(e, hand):
    prefix = f"/World/R1/{hand}_gripper_"
    return sorted(
        pair for pair in e.contact
        if any(p.startswith(prefix) for p in pair) and any(p.startswith(e.plate + "/") for p in pair)
    )


def rotation_error(desired, actual):
    return float((desired.inv() * Rotation.from_matrix(actual[:3, :3])).magnitude())


def holder_geometry(e):
    bed = e.world(BED)
    axes = bed[:3, :3]
    scale = np.linalg.norm(axes, axis=0)
    center = bed[:3, 3] + 0.5 * axes[:, 2]
    # The bed is authored with its long side in local X, whereas the
    # well plate's long side is local Y. Then the nominal target is the
    # already validated 180-degree handoff pose, rotated with the bed.
    long = int(np.argmax(scale[:2]))
    plate_y = axes[:, long] / scale[long]
    plate_z = axes[:, 2] / scale[2]
    plate_x = np.cross(plate_y, plate_z)
    align = Rotation.from_matrix(np.column_stack((plate_x, plate_y, plate_z)))
    return center, align


class Place:
    def __init__(self, e, plan, result, miss, pose, transform, history_type):
        self.e = e
        self.plan = plan
        self.result = result
        self.Miss = miss
        self.pose = pose
        self.transform = transform
        self.history_type = history_type
        self.original_record = e.record
        self.original_approach = e.approach_door
        self.original_stable_grasp = e.stable_top_grasp
        self.settled_exchange_grasp = None
        self.recording = False
        self.injected = False
        self.flags = []
        self.initial_nominal_grasp = None

    def record(self, action):
        if not self.recording:
            return
        e = self.e
        count = len(e.decisions)
        self.original_record(action)
        if len(e.decisions) == count:
            raise RuntimeError("Place action was executed without a decision record")
        e.decisions[-1][1]["task"] = INSTRUCTION
        e.actions[-1]["context"]["task"] = INSTRUCTION
        self.flags.append(not self.injected)

    def approach_exchange(self, hand, goal, **kwargs):
        """Perturb relative alignment during the actual top grasp, before place reset."""
        e = self.e
        if hand == "right" and e.phase == "Right hand / approach from above":
            changes = self.plan["changes"]
            translation = np.asarray(changes.get("plate_delta_tcp_m", (0, 0, 0)), dtype=float)
            yaw = float(changes.get("plate_yaw_deg", 0.0))
            self.initial_nominal_grasp = np.linalg.solve(goal, e.world(e.plate))
            if np.any(translation) or yaw:
                goal = goal.copy()
                goal[:3, :3] = Rotation.from_euler("z", -yaw, degrees=True).as_matrix() @ goal[:3, :3]
                goal[:3, 3] -= goal[:3, :3] @ translation
                kwargs["tol"] = min(kwargs.get("tol", 0.012), 0.0025)
        return self.original_approach(hand, goal, **kwargs)

    def stable_exchange_grasp(self, ticks, reference=None):
        e = self.e
        if e.phase == "Left arm / retract horizontally with gripper open":
            return self.original_stable_grasp(ticks, self.settled_exchange_grasp)
        if e.phase != "Left gripper / open with arm stationary" or reference is None:
            return self.original_stable_grasp(ticks, reference)

        # The randomized pinch can settle when the other hand unloads.
        # Check both contacts throughout and measure stability from the
        # settled pose during withdrawal and the Place reset.
        relative = reference
        for _ in range(ticks):
            e.ticks(1)
            if not e.both("right", e.plate):
                raise self.Miss("Randomized pinch lost paired contact during left-hand release")
            relative = np.linalg.solve(e.tcp("right"), e.world(e.plate))
            shift = float(np.linalg.norm(relative[:3, 3] - reference[:3, 3]))
            twist = math.degrees(rotation_error(Rotation.from_matrix(reference[:3, :3]), relative))
            if shift > 0.005 or twist > 5:
                raise self.Miss(f"Randomized pinch did not settle: {shift:.4f} m / {twist:.2f} deg")
        self.settled_exchange_grasp = self.original_stable_grasp(30, relative)
        return self.settled_exchange_grasp

    def start(self):
        e = self.e
        e.wrist = "right"
        offset = self.plan["changes"]
        nominal = e.tcp("right").copy()
        objective = nominal.copy()
        objective[:3, 3] += offset.get("tcp_delta_world_m", (0, 0, 0))
        requested_rotation = np.asarray(offset.get("tcp_delta_local_deg", (0, 0, 0)), dtype=float)
        objective[:3, :3] = nominal[:3, :3] @ Rotation.from_euler(
            "xyz", requested_rotation, degrees=True
        ).as_matrix()
        if self.plan["group"] == "hold_pose":
            e.mark("Reset / verify the sampled right TCP pose and hold")
            e.approach_door("right", objective, tol=0.002, rot_tol=0.027)
        e.stable_top_grasp(30)
        plate = e.world(e.plate)
        tcp = e.tcp("right")
        relative = np.linalg.solve(tcp, plate)
        position_error = float(np.linalg.norm(tcp[:3, 3] - objective[:3, 3]))
        angle_error = math.degrees(rotation_error(Rotation.from_matrix(objective[:3, :3]), tcp))
        if self.plan["group"] == "hold_pose" and (position_error > 0.004 or angle_error > 2.5):
            raise self.Miss(f"Sampled TCP pose missed by {position_error:.4f} m / {angle_error:.2f} deg")
        left_clearance = float(np.linalg.norm(e.tcp("left")[:3, 3] - plate[:3, 3]))
        if left_clearance < 0.10 or gripper_contacts(e, "left"):
            raise self.Miss("Left hand did not remain clear of the initial held plate")

        if self.initial_nominal_grasp is None:
            raise RuntimeError("No measured exchange approach before the place checkpoint")
        base = e.link("base_link")
        station = [*base[:2, 3].tolist(), math.degrees(math.atan2(base[1, 0], base[0, 0]))]
        seat, orientation = holder_geometry(e)
        grasp_delta = relative[:3, 3] - self.initial_nominal_grasp[:3, 3]
        grasp_rotation = Rotation.from_matrix(
            relative[:3, :3] @ self.initial_nominal_grasp[:3, :3].T
        ).as_rotvec()
        base_matrix = measured_pose(base)
        self.result["initial"] = {
            "base_pose_world": base_matrix,
            "station_xy_m_yaw_deg": station,
            "right_tcp_nominal_world": measured_pose(nominal),
            "right_tcp_target_world": measured_pose(objective),
            "right_tcp_actual_world": measured_pose(tcp),
            "right_tcp_actual_delta_world_m": (tcp[:3, 3] - nominal[:3, 3]).tolist(),
            "right_tcp_actual_delta_local_rpy_deg": Rotation.from_matrix(
                nominal[:3, :3].T @ tcp[:3, :3]
            ).as_euler("xyz", degrees=True).tolist(),
            "right_tcp_target_error_m": position_error,
            "right_tcp_target_error_deg": angle_error,
            "plate_pose_world": measured_pose(plate),
            "plate_pose_right_tcp": measured_pose(relative),
            "nominal_plate_pose_right_tcp": measured_pose(self.initial_nominal_grasp),
            "plate_delta_right_tcp_m": grasp_delta.tolist(),
            "plate_delta_right_tcp_deg": np.rad2deg(grasp_rotation).tolist(),
            "holder_xyz_m": seat.tolist(),
            "holder_quat_xyzw": orientation.as_quat().tolist(),
            "left_clearance_m": left_clearance,
            "right_grasp_verified": bool(e.both("right", e.plate)),
            "right_grasp_contacts": gripper_contacts(e, "right"),
        }
        if self.plan["group"] == "grasp_offset":
            requested_long = float(offset["plate_delta_tcp_m"][2])
            if grasp_delta[2] * np.sign(requested_long) < max(.001, .25 * abs(requested_long)):
                raise self.Miss(
                    f"Sampled grasp offset did not survive along the plate length: "
                    f"target {requested_long:.4f} m, measured {grasp_delta[2]:.4f} m"
                )
        e.start_tick = e.tick
        e.actions.clear()
        e.decisions.clear()
        e.frames.clear()
        e.labels.clear()
        e.times.clear()
        e.previous = None
        e.history = self.history_type()
        e.drift = e.turn = 0.0
        e.anchor = e.base_rules._at()
        e.max_base_xy = e.max_base_yaw = 0.0
        cache = e.G.XformCache()
        e.initial_fixed = np.stack([np.asarray(cache.GetLocalToWorldTransform(e.prims[k])).T
                                    for k in e.fixed_indices])
        e.mark("Place / physically verified right-hand grasp at the sampled reset")
        self.recording = True
        e.snapshot()

    def move_plate(self, target, orientation, *, seed=None, tol=0.007, rot_tol=0.047):
        e = self.e
        e._carry_check()
        plate = e.world(e.plate)
        goal = self.transform(target, orientation) @ np.linalg.solve(plate, e.tcp("right"))
        e.approach_door("right", goal, seed=seed, tol=tol, rot_tol=rot_tol)
        e._carry_check()

    def move_hand_up(self, height):
        e = self.e
        up = e.tcp("right").copy()
        up[2, 3] += height
        e.approach_door("right", up, tol=0.009, rot_tol=0.08)

    def measured_fault(self, seat, orientation):
        plate = self.e.world(self.e.plate)
        angle = (orientation.inv() * Rotation.from_matrix(plate[:3, :3])).as_euler("xyz", degrees=True)
        return {
            "observed_plate_world": measured_pose(plate),
            "plate_offset_to_holder_m": (plate[:3, 3] - seat).tolist(),
            "plate_rpy_from_target_deg": angle.tolist(),
        }

    def fault_begin(self, name, seat, orientation):
        e = self.e
        self.injected = True
        self.result["recovery"] = {
            "kind": name,
            "injected_steps": [],
            "before": self.measured_fault(seat, orientation),
            "fault_start_step": len(e.decisions),
        }

    def fault_observed(self, seat, orientation, **measured):
        e = self.e
        recovery = self.result["recovery"]
        start = recovery["fault_start_step"]
        if start == len(e.decisions) or any(self.flags[start:]):
            raise RuntimeError("No fault action with disabled expert supervision")
        self.injected = False
        recovery.update(
            injected_steps=list(range(start, len(e.decisions))),
            first_recovery_step=len(e.decisions),
            fault_tick=e.tick - e.start_tick,
            observed=True,
            **self.measured_fault(seat, orientation),
            **measured,
        )
        e.snapshot()

    def seat_fault(self, kind, seat, orientation, setting):
        e = self.e
        offset = np.asarray(setting.get("offset_xy_m", (0, 0)), dtype=float)
        yaw = float(setting.get("yaw_deg", 0.0))
        wrong_orientation = Rotation.from_euler("z", yaw, degrees=True) * orientation
        displaced = seat + np.r_[offset, 0.0]
        self.fault_begin(kind, seat, orientation)
        e.mark("Injected / approach the holder with a misplaced pose")
        self.move_plate(displaced + [0.0, 0.0, 0.045], wrong_orientation, tol=0.003, rot_tol=0.032)
        plate_error = self.measured_fault(seat, orientation)
        if kind in ("lateral", "rim") and np.dot(plate_error["plate_offset_to_holder_m"][:2], offset) < (
            0.007 * np.linalg.norm(offset)
        ):
            raise self.Miss("The physical plate did not reach the requested off-center state")
        if kind == "yaw" and plate_error["plate_rpy_from_target_deg"][-1] * np.sign(yaw) < 4:
            raise self.Miss("The physical plate did not reach the requested yaw error")

        extra = {}
        if kind == "rim":
            e.mark("Injected / descend before lateral alignment and contact the holder rim")
            extra["rim_contacts"] = self.descend_until_rim(
                displaced + [0.0, 0.0, float(setting.get("clearance_m", 0.002))], wrong_orientation
            )
        self.fault_observed(seat, orientation, **extra)
        e.mark("Recovery / lift clear before changing the plate alignment")
        self.move_hand_up(0.055)
        e._carry_check()
        if kind == "rim" and self.rim_contacts():
            raise self.Miss("Recovery did not fully disengage the holder rim")
        e.mark("Recovery / align above the center and lower vertically")
        self.move_plate(seat + [0.0, 0.0, 0.045], orientation)

    def rim_contacts(self):
        pairs = contact_pairs(self.e, self.e.plate, NEST)
        return [pair for pair in pairs if not any(p == BED or p == NEST + "/Base" for p in pair)]

    def descend_until_rim(self, target, orientation):
        e = self.e
        original_ticks = e.ticks
        observed = []

        class RimContact(Exception):
            pass

        def ticks_until_contact(count):
            for _ in range(count):
                original_ticks(1)
                current = self.rim_contacts()
                if current:
                    observed.extend(current)
                    raise RimContact

        if self.rim_contacts():
            raise self.Miss("Plate contacted the rim before the injected early descent")
        try:
            with patch.object(e, "ticks", new=ticks_until_contact):
                self.move_plate(target, orientation, tol=0.0014, rot_tol=0.028)
        except RimContact:
            joints = [e.dof(f"right_arm_joint{k}") for k in range(1, 8)]
            for joint in joints:
                e.dc.set_dof_position_target(joint, float(e.dc.get_dof_position(joint)))
        if not observed:
            raise self.Miss("Injected early descent did not cause physical rim contact")
        e._carry_check()
        return observed

    def release_fault(self, seat, orientation, setting):
        e = self.e
        offset = np.asarray(setting["offset_xy_m"], dtype=float)
        tabletop = e.world(TOP)
        table_height = float(tabletop[2, 3] + 0.5 * np.linalg.norm(tabletop[:3, 2]))
        target = np.r_[seat[:2] + offset, table_height]

        self.fault_begin("release", seat, orientation)
        e.mark("Injected / move to the table beside the holder")
        self.move_plate(target + [0.0, 0.0, 0.11], orientation)
        self.move_plate(
            target + [0.0, 0.0, float(setting.get("release_height_m", 0.009))],
            orientation, tol=0.002, rot_tol=0.035
        )
        before = e.world(e.plate)[:3, 3].copy()
        if contact_pairs(e, e.plate, NEST) or before[2] - table_height < 0.003:
            raise self.Miss("Premature release target was already supported or beyond the safe table drop")
        e.mark("Injected / open the right gripper before seating")
        e.grip("right", False)
        e.ticks(45)
        dropped = e.world(e.plate)
        drop_m = float(before[2] - dropped[2, 3])
        contacts = contact_pairs(e, e.plate, TOP)
        if (
            drop_m < 0.003
            or abs(dropped[2, 3] - table_height) > 0.003
            or np.linalg.norm(dropped[:2, 3] - seat[:2]) < 0.11
            or gripper_contacts(e, "right")
            or not contacts
        ):
            raise self.Miss("Early release did not produce a verified plate resting off-target on the table")
        self.fault_observed(seat, orientation, drop_m=drop_m, tabletop_contacts=contacts)
        e.mark("Recovery / withdraw, reapproach and regrasp the released plate")
        self.move_hand_up(0.063)
        self.regrasp(table_height)
        self.result["recovery"]["regrasp_verified"] = True
        e.mark("Right hand / carry to table, re-align after verified regrasp")
        self.move_plate(seat + [0.0, 0.0, 0.12], orientation, seed=SEATING_SEED)
        self.move_plate(seat + [0.0, 0.0, 0.045], orientation)

    def regrasp(self, table_height):
        e = self.e
        plate = e.world(e.plate)
        jaw = plate[:3, 0].copy()
        if jaw @ e.tcp("right")[:3, 1] < 0:
            jaw *= -1
        for height in (0.095, 0.070, 0.049):
            goal = self.pose(e.world(e.plate)[:3, 3] + [0.0, 0.0, height], [0.0, 0.0, -1.0], jaw)
            e.approach_door("right", goal, tol=0.004, rot_tol=0.06)
        joint = e.dof("right_gripper_joint")
        e.record(dict(op="gripper", hand="right", state="close"))
        for value in np.linspace(0.02, 0.97, 50):
            e.dc.set_dof_position_target(joint, float(value))
            e.ticks(8)
            if e.both("right", e.plate):
                e.dc.set_dof_position_target(joint, max(0.94, float(value)))
                e.ticks(36)
                if e.both("right", e.plate):
                    break
        else:
            raise self.Miss("Regrasp could not establish two-finger contact")
        grasp = e.stable_top_grasp(30)
        e.carry = True
        e.missed_ticks = 0
        anchor = e.tcp("right").copy()
        loaded_grasp = None
        pickup_shift = 0.0
        pickup_twist = 0.0
        for distance in (0.009, 0.019, 0.033, 0.050, 0.076):
            goal = anchor.copy()
            goal[2, 3] += distance
            e.approach_door("right", goal, tol=0.008, rot_tol=0.075)
            if loaded_grasp is not None:
                e.stable_top_grasp(6, loaded_grasp)
                continue

            # The plate can settle in the jaws as its weight transfers from
            # the table. Check both pads and bound the transfer before
            # establishing the reference used for the unsupported carry.
            for _ in range(6):
                e.ticks(1)
                if not e.both("right", e.plate):
                    raise self.Miss("Regrasp lost paired contact while picking up the plate")
                plate = e.world(e.plate)
                relative = np.linalg.solve(e.tcp("right"), plate)
                shift = float(np.linalg.norm(relative[:3, 3] - grasp[:3, 3]))
                twist = math.degrees(rotation_error(Rotation.from_matrix(grasp[:3, :3]), relative))
                pickup_shift = max(pickup_shift, shift)
                pickup_twist = max(pickup_twist, twist)
                if shift > 0.005 or twist > 5.0:
                    raise self.Miss(f"Regrasp did not settle during pickup: {shift:.4f} m / {twist:.2f} deg")
            clearance = float(plate[2, 3] - table_height)
            if clearance >= 0.040 and not contact_pairs(e, e.plate, TOP):
                loaded_grasp = e.stable_top_grasp(12, relative)
                self.result["recovery"].update(
                    regrasp_transfer_height_m=clearance,
                    regrasp_transfer_shift_m=pickup_shift,
                    regrasp_transfer_twist_deg=pickup_twist,
                )
        if loaded_grasp is None:
            raise self.Miss("Regrasp could not establish a stable loaded grip above the table")
        e.stable_top_grasp(30, loaded_grasp)
        lift = float(e.world(e.plate)[2, 3] - table_height)
        if lift < 0.055 or contact_pairs(e, e.plate, TOP):
            raise self.Miss("Regrasp did not lift the released plate away from the tabletop")
        self.result["recovery"]["regrasp_lift_m"] = lift

    def finish_place(self, seat, orientation):
        e = self.e
        e.mark("Place / guide the aligned plate into the holder")
        e._guide_into_nest(seat, orientation)
        e._carry_check()
        e.mark("Place / release the seated plate and withdraw")
        e.grip("right", False)
        self.move_hand_up(0.12)
        e.ticks(90)
        before = e.world(e.plate)[:3, 3].copy()
        e.ticks(60)
        plate = e.world(e.plate)
        pos = plate[:3, 3]
        xy_error = float(np.linalg.norm(pos[:2] - seat[:2]))
        height_error = float(abs(pos[2] - seat[2]))
        stable_drift = float(np.linalg.norm(before - pos))
        clearance = min(float(np.linalg.norm(e.tcp(hand)[:3, 3] - pos)) for hand in ("left", "right"))
        relative_rotation = orientation.inv() * Rotation.from_matrix(plate[:3, :3])
        relative_yaw = float(relative_rotation.as_euler("xyz", degrees=True)[-1])
        tilt = math.degrees(math.acos(float(np.clip(plate[2, 2], -1, 1))))
        support = contact_pairs(e, e.plate, BED)
        self.result.update(
            xy_error_m=xy_error, height_error_m=height_error, clearance_m=clearance,
            stability_drift_m=stable_drift, yaw_error_deg=relative_yaw, tilt_deg=tilt,
            holder_support_contacts=support, plate_final_world=measured_pose(plate),
        )
        if (
            xy_error > 0.005 or height_error > 0.002 or stable_drift > 0.002
            or clearance < 0.10 or abs(relative_yaw) > 8.0 or tilt > 2.6
            or not support or any(gripper_contacts(e, hand) for hand in ("left", "right"))
        ):
            raise self.Miss(
                f"Seat validation failed: XY {xy_error:.4f}, Z {height_error:.4f}, "
                f"clearance {clearance:.4f}, drift {stable_drift:.4f}, yaw {relative_yaw:.2f}, "
                f"tilt {tilt:.2f}, bed contacts {len(support)}"
            )

    def execute(self):
        e = self.e
        self.start()
        seat, orientation = holder_geometry(e)
        setting = self.plan.get("recovery")
        kind = setting["kind"] if setting else None
        e.mark("Right hand / carry to table from the sampled held pose")
        self.move_plate(seat + [0.0, 0.0, 0.12], orientation, seed=SEATING_SEED)
        if kind == "release":
            self.release_fault(seat, orientation, setting)
        elif kind in ("lateral", "yaw", "rim"):
            self.seat_fault(kind, seat, orientation, setting)
        elif kind is None:
            self.move_plate(seat + [0.0, 0.0, 0.045], orientation)
        else:
            raise ValueError(f"Unknown place recovery {kind}")
        self.finish_place(seat, orientation)
        self.result["max_base_drift_m"] = float(e.max_base_xy)
        self.result["max_base_yaw_deg"] = float(e.max_base_yaw)
        if e.max_base_xy > 0.001 or e.max_base_yaw > 0.12 or e.drift > 0.001 or e.turn > 0.1:
            raise self.Miss("Non-arm rigid body drift exceeded stationary place tolerance")
        if kind:
            self.result["recovery"]["success"] = True
        e.record({"op": "done"})
        e.mark("Passed / plate seated, released, and stable after retraction")
        e.snapshot()
        self.result["passed"] = True


def annotate_turns(case, flags):
    turns = case / "turns.jsonl"
    rows = [json.loads(line) for line in turns.read_bytes().splitlines()]
    if len(rows) != len(flags) or rows[-1]["action"] != {"op": "done"}:
        raise RuntimeError("Frozen capture did not preserve the complete Place decision sequence")
    pending = case / "turns_supervised.pending"
    with pending.open("w", encoding="utf-8") as output:
        for row, supervise in zip(rows, flags):
            row["supervise"] = supervise
            output.write(json.dumps(row, allow_nan=False) + "\n")
    pending.replace(turns)


def write_result(case, result):
    pending = case / "result.pending"
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(case / "result.json")


def run(app, case, plan):
    """Collect one place episode from an actual handoff checkpoint, then render its decisions."""
    from env.env import ENV, ROOT, TASK_CONFIG

    for folder in (ROOT / "experts/implementation", ENV / "controller"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    from agent_loop.history import EpisodeHistory
    from env.controller.simulator_core import Miss, pose, transform
    from experts import collect, handoff
    from station_rules import StationRules

    case = Path(case).resolve()
    result = {"task": "place", "group": plan["group"], "seed": plan["seed"], "passed": False}

    def place_policy(e):
        place = Place(e, plan, result, Miss, pose, transform, EpisodeHistory)
        e.record = place.record
        e.approach_door = place.approach_exchange
        if plan["group"] == "grasp_offset":
            e.stable_top_grasp = place.stable_exchange_grasp
        e.start_tick = e.tick
        e.active = True

        def override_seating(current):
            if current is not e:
                raise RuntimeError("The handoff checkpoint received a different environment")
            place.execute()

        try:
            with patch.object(StationRules, "_handoff_plate", new=override_seating):
                e.handoff()
        except Miss as error:
            failure(case, result, error, phase=e.phase, decisions=len(e.decisions))
            return result

        try:
            collect.finish(e, case, result)
            annotate_turns(case, place.flags)
            result["unsupervised_steps"] = [index for index, flag in enumerate(place.flags) if not flag]
            result["supervised_decisions"] = sum(place.flags)
            write_result(case, result)
        except Exception as error:
            failure(case, result, error, phase=e.phase, decisions=len(e.decisions), export=True)
        return result

    def station_context(raw):
        # The frozen handoff always reads XY offsets, whereas Place only has
        # those keys in its station group. Preserve the authored plan on disk.
        value = json.loads(raw)
        for key in ("robot_world_x_m", "robot_world_y_m"):
            value["changes"].setdefault(key, 0.0)
        return value

    try:
        with patch.object(handoff, "json", new=SimpleNamespace(loads=station_context)):
            return handoff.run(app, list(TASK_CONFIG).index("handoff"), case, policy=place_policy)
    except Miss as error:
        failure(case, result, error, phase="Reset / prepare physical handoff", decisions=0)
        return result


def failure(case, result, error, *, phase, decisions, export=False):
    result.update(passed=False, phase=phase, recorded_decisions=decisions, reason=str(error), trace=traceback.format_exc())
    result["physical_failure"] = not export
    if export:
        result["export_error"] = str(error)
    write_result(case, result)
