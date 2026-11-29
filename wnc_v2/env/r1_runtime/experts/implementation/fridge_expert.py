"""Independent R1 experts. The door, shelf and table stay in the measured scene."""
import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
V1 = HERE.parents[1] / "env/sim"

from env.controller.simulator_core import Episode, Miss, pose, transform, save
from door_control import DoorControl
from station_rules import StationRules

TASKS = ("open", "retrieve", "close", "handoff")
HANDS = ("left", "left", "right", "left")
from env.env import TASK_CONFIG

INSTRUCTIONS = tuple(TASK_CONFIG[t]["instruction"] for t in TASKS)
PADDLE = "/World/UpperDoor/Handle/Paddle"
SEAT = "/World/Table/Nest/Seat/Bed"


class BaseRules:
    """Station state shared with the original arm routines. The chassis is physically locked."""

    def __init__(self, env):
        self.e = env
        self.events = []
        self.busy = False

    def _at(self):
        m = self.e.link("base_link")
        return [*m[:2, 3], math.atan2(m[1, 0], m[0, 0])]

    def synchronize(self):
        pass


def start_scene(i, case):
    varied = case / "seeded_start.usda"
    if varied.is_file():
        return varied
    return Path(__file__).resolve().parents[2] / "env/sim/stations" / (TASKS[i] + ".usda")


class Expert(DoorControl, Episode):
    _station_waypoint = StationRules._station_waypoint

    def __init__(self, app, i, case, variant):
        self.active = False
        self.variant = variant
        self.actions = []
        self.phase = "Reset"
        self.frames = []
        self.labels = []
        self.times = []
        self.carry = False
        self.missed_ticks = 0
        self.pulling = False
        self.pushing = False
        self.contact_ticks = 0
        self.arc_start = None
        self.push_degrees = 0.0
        self.max_missed = 0
        self.wrist = HANDS[i]
        self.right_assisting = False
        self.right_gain = 0.0
        self.right_touch_ticks = 0
        self.anchor = None
        super().__init__(app, 1000, 0.0, i, scene_path=start_scene(i, case))
        self.case = case
        self.base_rules = BaseRules(self)

    def reset_grasp(self):
        from omni.isaac.dynamic_control import _dynamic_control
        from pxr import PhysxSchema

        # Reflect the calibrated arm joint targets on R1. The two official chains
        # have opposite joint signs under reflection in the robot's sagittal plane.
        targets = {}
        for h, other in [("left", "right"), ("right", "left")]:
            for k in range(1, 8):
                old = self.stage.GetPrimAtPath(f"/World/R1/joints/{other}_arm_joint{k}")
                targets[f"{h}_arm_joint{k}"] = -math.radians(
                    old.GetAttribute("drive:angular:physics:targetPosition").Get()
                )
        self.posture(targets)
        pr = self.stage.GetPrimAtPath(self.plate)
        support = self.P.RigidBodyAPI(pr).GetKinematicEnabledAttr()
        if not support.Get():
            raise Miss("Missing independent carry reset support")
        gravity = PhysxSchema.PhysxRigidBodyAPI.Apply(pr).CreateDisableGravityAttr(True)
        self.grip("left", False)
        tcp = self.tcp("left")
        jaw = tcp[:3, 1].copy()
        jaw[2] = 0.0
        jaw /= np.linalg.norm(jaw)
        up = np.array([0.0, 0.0, 1.0])
        axes = np.column_stack((jaw, np.cross(up, jaw), up))
        xyz = tcp[:3, 3] + 0.027 * tcp[:3, 0] - 0.021 * axes[:, 2]
        q = Rotation.from_matrix(axes).as_quat()
        body = self.dc.get_rigid_body(self.plate)
        state = _dynamic_control.Transform()
        state.p = tuple(xyz)
        state.r = tuple(q)
        self.dc.set_rigid_body_pose(body, state)
        pr.GetAttribute("xformOp:translate").Set(self.gf.Vec3d(*xyz))
        pr.GetAttribute("xformOp:orient").Set(self.gf.Quatf(float(q[3]), self.gf.Vec3f(*q[:3])))
        self.ticks(20)
        support.Set(False)
        self.dc.set_rigid_body_linear_velocity(body, (0.0, 0.0, 0.0))
        self.dc.set_rigid_body_angular_velocity(body, (0.0, 0.0, 0.0))
        joint = self.dof("left_gripper_joint")
        preload = 0.78
        for target in np.arange(0.04, 1.69, 0.035):
            self.dc.set_dof_position_target(joint, float(target))
            self.ticks(12)
            if self.both("left", self.plate):
                for v in np.arange(target, preload, 0.02):
                    self.dc.set_dof_position_target(joint, float(v))
                    self.ticks(7)
                self.dc.set_dof_position_target(joint, preload)
                break
        else:
            raise Miss("Left-hand grasp reset missed")
        self.ticks(20)
        gravity.Set(False)
        self.ticks(60)
        local0 = np.linalg.solve(self.tcp("left"), self.world(self.plate))[:3, 3]
        for _ in range(20):
            self.ticks(6)
            self._carry_check()
            local = np.linalg.solve(self.tcp("left"), self.world(self.plate))[:3, 3]
            if np.linalg.norm(local - local0) > 0.006:
                raise Miss("Unstable left-hand grasp at reset")
        assert not gravity.Get() and not support.Get()
        self.carry = True

    def posture(self, targets):
        joints = [self.dof(k) for k in targets]
        q = np.array([self.dc.get_dof_position(j) for j in joints])
        v = np.array(list(targets.values()))
        self.record(dict(op="joint_posture", targets=targets))
        for t in np.linspace(0, 1, 76)[1:]:
            for j, a in zip(joints, q + (v - q) * (3 * t * t - 2 * t**3)):
                self.dc.set_dof_position_target(j, float(a))
            self.ticks(6)
        self.ticks(90)

    def _carry_check(self):
        if not self.both("left", self.plate):
            raise Miss("Left fingers lost the plate")

    def mark(self, phase):
        self.phase = phase
        print("PHASE", phase, flush=True)

    def record(self, action):
        if not self.active:
            return
        if self.base_rules.busy:
            if action["op"] != "move_base":
                raise RuntimeError("Arm label during a base-only interval")
            return
        if action["op"] not in ("joint_posture", "move_tcp", "gripper", "done"):
            raise ValueError(f"Action outside the arm interface: {action}")
        if action.get("hand", self.wrist) != self.wrist:
            raise ValueError("Wrong active hand in the expert label")
        ctx = self.decision_context(self.wrist)
        ctx["task"] = INSTRUCTIONS[self.task]
        ctx["last_base_event"] = self.base_rules.events[-1]["rule"] if self.base_rules.events else None
        self.actions.append(dict(tick=self.tick - self.start_tick, context=ctx, action=action))

    def snapshot(self):
        cache = self.G.XformCache()
        self.frames.append(
            np.stack([np.asarray(cache.GetLocalToWorldTransform(p)).T for p in self.prims]).astype("float32")
        )
        self.times.append(self.tick - self.start_tick)
        self.labels.append(self.phase)

    def ticks(self, n):
        if not self.active:
            return super().ticks(n)
        while n:
            dt = min(3, n, 20 - (self.tick - self.start_tick) % 20)
            super().ticks(dt)
            n -= dt
            if self.carry or self.pulling:
                held = self.both("left", self.plate) if self.carry else self.both("left", PADDLE)
                self.missed_ticks = 0 if held else self.missed_ticks + dt
                self.max_missed = max(self.max_missed, self.missed_ticks)
                if self.missed_ticks > 12:
                    raise Miss("Lost paired finger contact during transport or pull")
            if self.pushing:
                angle = self.angle("UpperDoor", "z")
                touch = self.door_touch("right")
                if touch:
                    self.contact_ticks += dt
                    if self.arc_start is None:
                        self.arc_start = angle
                    self.push_degrees = max(self.push_degrees, self.arc_start - angle)
                else:
                    self.arc_start = None
            if self.anchor is not None:
                x, y, yaw = self.base_rules._at()
                self.max_base_xy = max(self.max_base_xy, math.hypot(x - self.anchor[0], y - self.anchor[1]))
                self.max_base_yaw = max(
                    self.max_base_yaw, abs(math.degrees(math.remainder(yaw - self.anchor[2], 2 * math.pi)))
                )
                if self.max_base_xy > 0.025 or self.max_base_yaw > 2.5:
                    raise Miss("Base moved from its stationary opening pose")
            if self.right_assisting:
                angle = self.angle("UpperDoor", "z")
                if self.door_touch("right") and not self.door_touch("left"):
                    self.right_touch_ticks += dt
                    self.right_gain += max(0.0, angle - self.last_angle)
                self.last_angle = angle
            if (self.tick - self.start_tick) % 20 == 0:
                self.snapshot()

    def door_touch(self, h):
        return any(
            any("/World/UpperDoor/" in a for a in pair)
            and any("/R1/" + h + "_gripper_" in a and "_finger_link/" in a for a in pair)
            for pair in self.contact
        )

    def open_door(self):
        self.mark("Base / park before interacting")
        self.base_rules.synchronize()
        from ready_pose import READY

        self.posture({f"{s}_arm_joint{k}": v for s, qs in READY.items() for k, v in enumerate(qs, 1)})
        self.posture({f"leg_joint{k}": 0.0 for k in range(1, 6)})
        self.grip("left", False)

        def goal(gap):
            return self.world("/World/UpperDoor") @ pose([-0.551 - gap, -0.0075, 0.07], [1, 0, 0], [0, -1, 0])

        self.mark("Left hand / approach and pinch the green paddle")
        self.move("left", goal(0.045), True)
        self.move("left", goal(0))
        if abs(self.angle("UpperDoor", "z")) > 6:
            raise Miss("Door moved before the left-hand grasp")
        self.grip("left", True, PADDLE)
        self.pulling = True
        self.mark("Left hand / pull with the base stationary")
        held = np.linalg.solve(self.world("/World/UpperDoor"), self.tcp("left"))
        start = self.angle("UpperDoor", "z")
        hinge = self.world("/World/UpperDoor")[:3, 3]
        target = [42, 43, 43, 46][self.variant % 4]
        for a in np.arange(start + 2.0, target + 2.0, 2.0):
            g = transform(hinge, Rotation.from_euler("z", a, degrees=True)) @ held
            self.move("left", g, True)
        angle = self.angle("UpperDoor", "z")
        if angle < 27 or angle > 72 or not self.both("left", PADDLE):
            raise Miss(f"Left-hand pull stopped at {angle:.1f} deg")
        self.pulling = False
        self.mark("Left hand / release and clear for right hand")
        self.grip("left", False)
        g = self.tcp("left").copy()
        g[:3, 3] -= 0.14 * g[:3, 0]
        self.move("left", g, True)
        if self.door_touch("left"):
            raise Miss("Left hand has not released the door")
        left_angle = angle
        self.wrist = "right"
        self.mark("Right hand / approach the inside lower edge")
        self.grip("right", True)

        def fingertip(deg, radial, side, height):
            leaf = transform(hinge, Rotation.from_euler("z", deg, degrees=True))
            p = (leaf @ np.array([-radial, side, height - hinge[2], 1.0]))[:3]
            return pose(p, [0, 0, 1], [-1, 0, 0])

        a = self.angle("UpperDoor", "z")
        radius = 0.30 if self.variant % 2 == 0 else 0.34
        self.move("right", fingertip(a, radius, 0.090, 0.745), True)
        self.approach_door("right", fingertip(a, radius, 0.075, 0.862), tol=0.012)
        before = self.angle("UpperDoor", "z")
        self.right_assisting = True
        self.last_angle = before
        self.mark("Right fingers / push the door past 90 degrees")
        for a in np.arange(before, 108.0, 1.8):
            self.approach_door("right", fingertip(a, radius, 0.026, 0.87), tol=0.016, rot_tol=0.18)
            self.ticks(6)
            if self.angle("UpperDoor", "z") >= 97:
                break
        self.right_assisting = False
        pushed = self.angle("UpperDoor", "z")
        if self.right_touch_ticks < 12 or self.right_gain < 8.0 or pushed - before < 15.0:
            raise Miss(
                f"Insufficient right-finger push: {self.right_touch_ticks} ticks, {self.right_gain:.1f} contact degrees, final {pushed:.1f}"
            )
        self.mark("Right hand / withdraw below the door")
        g = self.tcp("right").copy()
        g[2, 3] -= 0.15
        self.approach_door("right", g, tol=0.018)
        self.ticks(120)
        angle = self.angle("UpperDoor", "z")
        if angle <= 90 or any(self.door_touch(h) for h in ("left", "right")):
            raise Miss("Door did not remain clear and open")
        return dict(
            door_deg=angle,
            left_pull_deg=left_angle,
            right_start_deg=before,
            right_end_deg=pushed,
            right_finger_contact_ticks=self.right_touch_ticks,
            right_contact_gain_deg=self.right_gain,
            peak_base_xy_m=self.max_base_xy,
            peak_base_yaw_deg=self.max_base_yaw,
        )

    def retrieve(self):
        self.mark("Left hand / approach the open fridge")
        self.base_rules.synchronize()
        self.mark("Left hand / pinch, lift and withdraw the plate")
        start = self.world(self.plate)[:3, 3].copy()
        self.shelf_initial_height = start[2]
        self._pick_shelf_plate()
        end = self.world(self.plate)[:3, 3]
        return dict(
            left_holds_plate=self.both("left", self.plate),
            height_gain_m=end[2] - start[2],
            plate_world_y_m=end[1],
        )

    def close_door(self):
        self.mark("Left hand / hold plate; right hand / approach door")
        self.base_rules.synchronize()
        self.grip("right", True)
        aim = lambda p: pose(p, [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0])
        self.move("right", aim([0.44, -0.64, 0.93]), True)
        self.approach_door("right", aim([0.44, -0.55, 0.93]), tol=0.012)
        if self.angle("UpperDoor", "z") < 75:
            raise Miss("Door moved before the right-hand push")
        self.mark("Right hand / push door; left hand / retain plate")
        self.pushing = True
        for _ in range(65):
            if self.angle("UpperDoor", "z") < 3:
                break
            point = (self.world("/World/UpperDoor") @ np.array([-0.51, 0.014, 0.07, 1]))[:3] - [0, 0.035, 0.0]
            tcp = self.tcp("right")[:3, 3]
            delta = point - tcp
            self.approach_door(
                "right",
                aim(tcp + delta * min(1.0, 0.022 / max(1e-8, np.linalg.norm(delta)))),
                tol=0.008,
                rot_tol=0.14,
            )
            self.ticks(8)
        self.pushing = False
        if self.push_degrees < 2:
            raise Miss(f"Right-finger push only {self.push_degrees:.2f} degrees")
        self.mark("Right hand / withdraw after closing")
        target = self.tcp("right").copy()
        target[:3, 3] += [0, -0.13, 0.025]
        self.approach_door("right", target, tol=0.014)
        self.ticks(120)
        self._carry_check()
        a = self.angle("UpperDoor", "z")
        if abs(a) > 4 or self.door_touch("right"):
            raise Miss("Door did not stay closed after withdrawal")
        return dict(
            door_deg=a,
            left_holds_plate=True,
            right_contact_ticks=self.contact_ticks,
            right_push_deg=self.push_degrees,
        )

    def dock(self, station):
        assert station == "handoff"
        self.base_rules.synchronize()
        self.mark("Left hand / lower plate into the handoff stand")

    def handoff(self):
        self.mark("Left hand / carry plate to the handoff table")
        self._handoff_plate()
        bed = self.world(SEAT)
        p = self.world(self.plate)[:3, 3]
        gap = np.linalg.norm(self.tcp("left")[:3, 3] - p)
        if gap < 0.10:
            raise Miss("Left hand has not withdrawn from the stand")
        return dict(
            left_holds_plate=False, xy_error_m=np.linalg.norm(p[:2] - bed[:2, 3]), left_clearance_m=gap
        )

    def _pick_shelf_plate(self):
        self.grip("left", False)
        initial = self.world(self.plate).copy()
        # Approach slightly downward so the wrist housing clears the shelf lip.
        forward = initial[:3, 1] - math.tan(math.radians(4)) * initial[:3, 2]
        pre = pose(initial[:3, 3] - .325 * initial[:3, 1] + [0., 0., .038],
                   forward, -initial[:3, 0])
        seed = [0.5417, -1.0606, -0.1979, -1.247, -0.5954, 0.0624, -0.1098]
        self.approach_door("left", pre, seed=seed, tol=0.012)
        # Hold the arm posture. Advance against the measured fingers and plate,
        # correcting their alignment continuously instead of chasing a base dock.
        self.base_rules.require("left_pregrasp_aligned_insert")
        if abs(self.tcp("left")[2, 3] - self.world(self.plate)[2, 3] - 0.027) > 0.012:
            raise Miss("Finger height changed during shelf insertion")
        # Take up the free stroke gradually and demand sustained contact.
        joint = self.dof("left_gripper_joint")
        self.record({"op": "gripper", "hand": "left", "state": "close"})
        for command in np.linspace(0.10, 1.65, 27):
            self.dc.set_dof_position_target(joint, float(command))
            self.ticks(10)
            if self.both("left", self.plate):
                self.dc.set_dof_position_target(joint, min(1.25, float(command)+.13))
                break
        stable = 0
        for _ in range(180):
            self.ticks(1)
            stable = stable + 1 if self.both("left", self.plate) else 0
            if stable >= 18:
                break
        else:
            relative = np.linalg.inv(self.tcp("left")) @ self.world(self.plate)
            raise Miss(f"Plate pinch missed; plate origin in TCP frame {relative[:3,3].round(3)}")
        self.carry = True
        self.ticks(48)
        self._carry_check()
        lifted = self.tcp("left").copy()
        lifted[2, 3] += 0.065
        self.follow_door("left", lifted, part=self.plate, tol=0.012)
        self.base_rules.require("left_plate_lifted_withdraw")
        self.ticks(60)
        self._carry_check()
        plate = self.world(self.plate)[:3, 3]
        if plate[2] < initial[2, 3] + 0.035 or plate[1] > -0.08:
            raise Miss("Plate has not cleared its source support")

    def _shelf_drive(self, standoff):
        body = self.dc.get_articulation_root_body(self.arts[self.actor])
        for k in range(1800):
            tcp, plate, base = self.tcp("left"), self.world(self.plate), self.link("base_link")
            if self.angle("UpperDoor", "z") < 75.0:
                raise Miss("Open refrigerator door obstructed shelf entry")
            if standoff is None:
                self._carry_check()
                error = np.array([0.0, -0.115 - plate[1, 3]])
            else:
                error = plate[:2, 3] - standoff * plate[:2, 1] - tcp[:2, 3]
            if np.linalg.norm(error) < 0.005:
                break
            v = error * min(2.0, 0.09 / max(1e-8, np.linalg.norm(error)))
            yaw = math.atan2(base[1, 0], base[0, 0])
            wz = np.clip(28.0 * (math.pi / 2 - yaw), -0.85, 0.85)
            if k % 120 == 0:
                local = base[:2, :2].T @ error
                self.record(
                    dict(
                        op="move_base", dx=float(local[0]), dy=float(local[1]), dyaw=float(math.pi / 2 - yaw)
                    )
                )
            lin = self.dc.get_rigid_body_linear_velocity(body)
            ang = self.dc.get_rigid_body_angular_velocity(body)
            self.dc.set_rigid_body_linear_velocity(body, (float(v[0]), float(v[1]), lin.z))
            self.dc.set_rigid_body_angular_velocity(body, (ang.x, ang.y, float(wz)))
            self.ticks(1)
        else:
            raise Miss(f"Shelf base tracking stalled with TCP error {error.round(3)}")
        self.dc.set_rigid_body_linear_velocity(body, (0.0, 0.0, 0.0))
        self.dc.set_rigid_body_angular_velocity(body, (0.0, 0.0, 0.0))

    def _handoff_plate(self):
        self.dock("handoff")
        s = self.world("/World/Table/Nest/Seat/Bed")
        seat = s[:3, 3].copy()
        seat[2] += 0.5 * np.linalg.norm(s[:3, 2])
        # Align the long axis with world Y, then descend with the fingers
        # outside the short sides so they can open above the nest rim.
        orientation = Rotation.from_euler("z", 180.0, degrees=True)
        seed = [-0.278, -0.938, 1.212, -1.428, 0.410, -0.620, 1.158]
        for height in (0.12, 0.045):
            self._carry_check()
            plate = self.world(self.plate)
            offset = np.linalg.inv(plate) @ self.tcp("left")
            target = transform(seat + [0.0, 0.0, height], orientation) @ offset
            self.approach_door("left", target, seed=seed, tol=0.008, rot_tol=0.045)
            seed = None
        self._guide_into_nest(seat, orientation)
        self._carry_check()
        self.carry = False
        self.mark("Left hand / release and withdraw")
        self.grip("left", False)
        retract = self.tcp("left").copy()
        retract[2, 3] += 0.12
        self.approach_door("left", retract, tol=0.012)
        self.ticks(90)
        before = self.world(self.plate)[:3, 3].copy()
        self.ticks(60)
        plate = self.world(self.plate)
        pos = plate[:3, 3]
        touch = any(
            any(self.plate + "/" in a for a in pair) and any("/R1/left_gripper_" in a for a in pair)
            for pair in self.contact
        )
        if (
            touch
            or np.linalg.norm(before - pos) > 0.002
            or np.linalg.norm(pos[:2] - seat[:2]) > 0.005
            or abs(pos[2] - seat[2]) > 0.002
            or abs(plate[1, 1]) < 0.99
            or plate[2, 2] < 0.999
        ):
            raise Miss(
                f"Plate after release misaligned or unsupported: offset {(pos-seat).round(4)}, contact {touch}"
            )

    def _guide_into_nest(self, seat, orientation):
        # The seat and the plate have the same nominal width. Follow the plate
        # frame during entry so wrist compliance cannot leave a corner on the lip.
        joints = [self.dof(f"left_arm_joint{i}") for i in range(1, 8)]
        limits = np.array([lim for _, axis, lim in self.chains["left"] if axis is not None])
        command = np.array([self.dc.get_dof_position(j) for j in joints])
        for clearance in (0.018, 0.010, 0.006, 0.002, 0.0006):
            goal = transform(seat + [0.0, 0.0, clearance], orientation)
            tcp_goal = goal @ np.linalg.inv(self.world(self.plate)) @ self.tcp("left")
            local = np.linalg.inv(self.link("base_link")) @ tcp_goal
            self.record(
                dict(
                    op="move_tcp",
                    hand="left",
                    xyz=local[:3, 3].round(5).tolist(),
                    quat_xyzw=Rotation.from_matrix(local[:3, :3]).as_quat().round(5).tolist(),
                )
            )
            stable = 0
            for _ in range(220):
                self._carry_check()
                plate = self.world(self.plate)
                position = goal[:3, 3] - plate[:3, 3]
                rotation = Rotation.from_matrix(goal[:3, :3] @ plate[:3, :3].T).as_rotvec()
                xy_tol, rot_tol = (0.0012, 0.025) if clearance <= 0.006 else (0.0006, 0.009)
                aligned = (
                    max(abs(position[:2])) < xy_tol
                    and abs(position[2]) < 0.0012
                    and max(abs(rotation)) < rot_tol
                )
                stable = stable + 1 if aligned else 0
                if stable >= 6:
                    break
                links = [self.world(f"/World/{self.actor}/left_arm_link{i}") for i in range(1, 8)]
                axes = np.array([link[:3, 2] / np.linalg.norm(link[:3, 2]) for link in links])
                origins = np.array([link[:3, 3] for link in links])
                jac = np.vstack((np.cross(axes, plate[:3, 3] - origins).T, 0.22 * axes.T))
                step = np.r_[np.clip(position, -0.002, 0.002), 0.22 * np.clip(rotation, -0.012, 0.012)]
                dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.0003 * np.eye(6), step)
                actual = np.array([self.dc.get_dof_position(j) for j in joints])
                command = actual + np.clip(command - actual, -0.07, 0.07) + 0.58 * np.clip(dq, -0.017, 0.017)
                command = np.clip(command, limits[:, 0] + 1e-4, limits[:, 1] - 1e-4)
                for joint, value in zip(joints, command):
                    self.dc.set_dof_position_target(joint, float(value))
                self.ticks(4)
            else:
                raise Miss(
                    f"Seat entry stalled at {clearance:.4f} m: position {position}, rotation {rotation}"
                )

    def run_task(self):
        i = self.task
        if i >= 2:
            self.reset_grasp()
        d = self.angle("UpperDoor", "z")
        if (i in (0, 3) and abs(d) > 4) or (i in (1, 2) and d <= 90):
            raise Miss(f"Invalid initial door angle {d:.1f}")
        if i == 1:
            shelf = self.world("/World/Fridge/Shelf")
            p = self.world(self.plate)
            if abs(p[2, 3] - shelf[2, 3] - 0.5 * np.linalg.norm(shelf[:3, 2])) > 0.008:
                raise Miss("Plate missing from shelf")
        self.prims = [p for p in self.stage.Traverse() if p.HasAPI(self.P.RigidBodyAPI)]
        self.start_tick = self.tick
        self.active = True
        self.snapshot()
        outcome = (self.open_door, self.retrieve, self.close_door, self.handoff)[i]()
        self.record({"op": "done"})
        self.mark("Passed")
        self.snapshot()
        return outcome
