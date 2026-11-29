from fridge_expert import (
    BaseRules,
    DoorControl,
    Episode,
    Expert as CommonExpert,
    HANDS,
    INSTRUCTIONS,
    Miss,
    PADDLE,
    SEAT,
    StationRules,
    TASKS,
    pose,
    start_scene,
    transform,
)
import math
import numpy as np
from scipy.spatial.transform import Rotation


class Expert(CommonExpert):
    nest_approach_xy_tol = 0.0006
    nest_seating_xy_tol = 0.0012
    reset_preload = 0.78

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
        self.first_touch_angle = None
        self.first_touch_tick = None
        self.max_contact_speed = 0.0
        self.unintended_door_contact = False
        self.anchor = None
        super(CommonExpert, self).__init__(app, 1000, 0.0, i, scene_path=start_scene(i, case))
        self.case = case
        self.base_rules = BaseRules(self)

    def reset_plate_pose(self):
        tcp = self.tcp("left")
        jaw = tcp[:3, 1].copy()
        jaw[2] = 0.0
        jaw /= np.linalg.norm(jaw)
        up = np.array([0.0, 0.0, 1.0])
        axes = np.column_stack((jaw, np.cross(up, jaw), up))
        xyz = tcp[:3, 3] + 0.027 * tcp[:3, 0] - 0.021 * axes[:, 2]
        return (axes, xyz)

    def reset_grasp(self):
        from omni.isaac.dynamic_control import _dynamic_control
        from pxr import PhysxSchema

        targets = {}
        for (h, other) in [("left", "right"), ("right", "left")]:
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
        (axes, xyz) = self.reset_plate_pose()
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
        preload = self.reset_preload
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
        assert not gravity.Get() and (not support.Get())
        self.carry = True

    def ticks(self, n):
        if not self.active:
            return super(CommonExpert, self).ticks(n)
        while n:
            dt = min(1 if self.right_assisting else 3, n, 20 - (self.tick - self.start_tick) % 20)
            super(CommonExpert, self).ticks(dt)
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
                (x, y, yaw) = self.base_rules._at()
                self.max_base_xy = max(self.max_base_xy, math.hypot(x - self.anchor[0], y - self.anchor[1]))
                self.max_base_yaw = max(
                    self.max_base_yaw, abs(math.degrees(math.remainder(yaw - self.anchor[2], 2 * math.pi)))
                )
                if self.max_base_xy > 0.025 or self.max_base_yaw > 2.5:
                    raise Miss("Base moved from its stationary opening pose")
            if self.right_assisting:
                angle = self.angle("UpperDoor", "z")
                for pair in self.contact:
                    if any(("/World/UpperDoor/" in p for p in pair)) and any(
                        ("/World/R1/" in p for p in pair)
                    ):
                        if not any(("/R1/right_gripper_" in p and "_finger_link/" in p for p in pair)):
                            self.unintended_door_contact = True
                if self.door_touch("right") and (not self.door_touch("left")):
                    if self.first_touch_angle is None:
                        self.first_touch_angle = angle
                        self.first_touch_tick = self.tick
                    self.right_touch_ticks += dt
                    self.right_gain += max(0.0, angle - self.last_angle)
                    self.max_contact_speed = max(self.max_contact_speed, (angle - self.last_angle) * 120 / dt)
                self.last_angle = angle
            if (self.tick - self.start_tick) % 20 == 0:
                self.snapshot()

    def open_door(self):
        self.mark("Base / park before interacting")
        self.base_rules.synchronize()
        from ready_pose import READY

        self.posture({f"{s}_arm_joint{k}": v for (s, qs) in READY.items() for (k, v) in enumerate(qs, 1)})
        self.posture({f"leg_joint{k}": 0.0 for k in range(1, 6)})
        self.grip("left", False)

        def goal(gap):
            return self.world("/World/UpperDoor") @ pose([-0.551 - gap, -0.0075, 0.07], [1, 0, 0], [0, -1, 0])

        self.mark("Left hand / approach and pinch the green paddle")
        try:
            self.move("left", goal(0.045), True)
        except Miss:
            self.approach_door("left", goal(0.045), tol=0.013)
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
        if angle < 27 or angle > 72 or (not self.both("left", PADDLE)):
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
        radius = 0.3 if self.variant % 2 == 0 else 0.34
        self.move("right", fingertip(a, radius, 0.09, 0.745), True)
        self.approach_door("right", fingertip(a, radius, 0.075, 0.862), tol=0.012)
        resting = self.angle("UpperDoor", "z")
        self.ticks(72)
        before = self.angle("UpperDoor", "z")
        if abs(resting - before) > 0.35 or self.door_touch("left") or self.door_touch("right"):
            raise Miss("Door or hands moving before the isolated right-hand push")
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
        contact_onset = self.first_touch_angle is not None and abs(self.first_touch_angle - before) < 1.5
        if (
            not contact_onset
            or self.unintended_door_contact
            or self.right_touch_ticks < 10
            or (self.max_contact_speed < 5.0)
            or (self.right_gain < 2.0)
            or (pushed - before < 30.0)
        ):
            raise Miss(
                f"Right-finger impulse not verified: self.first_touch_angle={self.first_touch_angle!r} before={before!r} self.unintended_door_contact={self.unintended_door_contact!r} self.right_touch_ticks={self.right_touch_ticks!r} self.right_gain={self.right_gain!r} self.max_contact_speed={self.max_contact_speed!r} pushed={pushed!r}"
            )
        self.mark("Right hand / withdraw below the door")
        g = self.tcp("right").copy()
        g[2, 3] -= 0.15
        self.approach_door("right", g, tol=0.018)
        self.ticks(120)
        angle = self.angle("UpperDoor", "z")
        if angle <= 90 or any((self.door_touch(h) for h in ("left", "right"))):
            raise Miss("Door did not remain clear and open")
        return dict(
            door_deg=angle,
            left_pull_deg=left_angle,
            right_start_deg=before,
            right_end_deg=pushed,
            right_finger_contact_ticks=self.right_touch_ticks,
            right_contact_gain_deg=self.right_gain,
            right_impulse_verified=True,
            right_contact_onset_deg=self.first_touch_angle,
            pre_push_drift_deg=abs(before - resting),
            right_contact_speed_deg_s=self.max_contact_speed,
            peak_base_xy_m=self.max_base_xy,
            peak_base_yaw_deg=self.max_base_yaw,
        )

    def release_target(self):
        retract = self.tcp("left").copy()
        retract[2, 3] += 0.12
        return retract

    def _handoff_plate(self):
        self.dock("handoff")
        s = self.world("/World/Table/Nest/Seat/Bed")
        seat = s[:3, 3].copy()
        seat[2] += 0.5 * np.linalg.norm(s[:3, 2])
        orientation = Rotation.from_euler("z", 180.0, degrees=True)
        self.approach_nest(seat, orientation)
        self._guide_into_nest(seat, orientation)
        self._carry_check()
        self.carry = False
        self.mark("Left hand / release and withdraw")
        self.grip("left", False)
        self.approach_door("left", self.release_target(), tol=0.012)
        self.ticks(90)
        before = self.world(self.plate)[:3, 3].copy()
        self.ticks(60)
        plate = self.world(self.plate)
        pos = plate[:3, 3]
        touch = any(
            (
                any((self.plate + "/" in a for a in pair)) and any(("/R1/left_gripper_" in a for a in pair))
                for pair in self.contact
            )
        )
        if (
            touch
            or np.linalg.norm(before - pos) > 0.002
            or np.linalg.norm(pos[:2] - seat[:2]) > 0.005
            or (abs(pos[2] - seat[2]) > 0.002)
            or (abs(plate[1, 1]) < 0.99)
            or (plate[2, 2] < 0.999)
        ):
            raise Miss(
                f"Plate after release misaligned or unsupported: offset {(pos - seat).round(4)}, contact {touch}"
            )

    def approach_nest(self, seat, orientation):
        seed = [-0.278, -0.938, 1.212, -1.428, 0.41, -0.62, 1.158]
        for height in (0.12, 0.045):
            self._carry_check()
            plate = self.world(self.plate)
            offset = np.linalg.inv(plate) @ self.tcp("left")
            target = transform(seat + [0.0, 0.0, height], orientation) @ offset
            self.approach_door("left", target, seed=seed, tol=0.008, rot_tol=0.045)
            seed = None

    def _guide_into_nest(self, seat, orientation):
        joints = [self.dof(f"left_arm_joint{i}") for i in range(1, 8)]
        limits = np.array([lim for (_, axis, lim) in self.chains["left"] if axis is not None])
        command = np.array([self.dc.get_dof_position(j) for j in joints])
        for clearance in (0.018, 0.01, 0.006, 0.002, 0.0006):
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
                (xy_tol, rot_tol) = (
                    (self.nest_seating_xy_tol, 0.025)
                    if clearance <= 0.006
                    else (self.nest_approach_xy_tol, 0.009)
                )
                aligned = (
                    max(abs(position[:2])) < xy_tol
                    and abs(position[2]) < 0.0012
                    and (max(abs(rotation)) < rot_tol)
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
                command = np.clip(command, limits[:, 0] + 0.0001, limits[:, 1] - 0.0001)
                for (joint, value) in zip(joints, command):
                    self.dc.set_dof_position_target(joint, float(value))
                self.ticks(4)
            else:
                raise Miss(
                    f"Seat entry stalled at {clearance:.4f} m: position {position}, rotation {rotation}"
                )
