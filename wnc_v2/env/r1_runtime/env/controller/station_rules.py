"""Physical docking, table release and deliberate MEGA flap press."""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from env.controller.simulator_core import Miss, pose, transform


class StationRules:
    def _carry_check(self):
        if not self.both("right", self.plate):
            raise Miss("Right gripper lost the transported plate")

    def drive_base(self, goal):
        if self.task != 4:
            return super().drive_base(goal)
        self._station_waypoint(*goal, record=False, loaded=False)

    def _station_waypoint(self, x, y, heading, record=True, loaded=True):
        """Stop inside the original 12 mm / .025 rad tolerances under load."""
        body = self.dc.get_articulation_root_body(self.arts[self.actor])
        target = np.array([x, y])
        if record:
            self.record(dict(op="station_waypoint", world_xy=[x, y], yaw=heading))
        stable = 0
        for _ in range(1800):
            m = self.link("base_link")
            err = target - m[:2, 3]
            yaw = heading - math.atan2(m[1, 0], m[0, 0])
            yaw = math.atan2(math.sin(yaw), math.cos(yaw))
            stable = stable + 1 if np.linalg.norm(err) < 0.012 and abs(yaw) < 0.025 else 0
            if stable >= 6:
                break
            v = err * min(7.0, 0.29 / max(1e-7, np.linalg.norm(err)))
            wz = float(np.clip(9.0 * yaw, -0.45, 0.45))
            vz = self.dc.get_rigid_body_linear_velocity(body).z
            w = self.dc.get_rigid_body_angular_velocity(body)
            self.dc.set_rigid_body_linear_velocity(body, (float(v[0]), float(v[1]), vz))
            self.dc.set_rigid_body_angular_velocity(body, (w.x, w.y, wz))
            self.ticks(4)
            if self.task == 5 and (not self.latched or abs(self.angle("Flap", "y")) > 4.0):
                raise Miss("Flap moved during transit before deliberate left hand press")
        else:
            raise Miss(f"Station waypoint failed at {np.linalg.norm(err):.3f} m, {math.degrees(yaw):.2f} deg")
        self.dc.set_rigid_body_linear_velocity(body, (0.0, 0.0, 0.0))
        self.dc.set_rigid_body_angular_velocity(body, (0.0, 0.0, 0.0))
        if loaded:
            self._carry_check()

    def dock(self, station):
        if self.task not in (3, 5):
            return super().dock(station)
        self.unlock_base()
        self.record(dict(op="dock", station=station))
        if station == "handoff":
            # Rotate in clear space, then approach along the north side of the table.
            x, y = self.link("base_link")[:2, 3]
            heading = math.radians(-86.0)
            waypoints = [(x, y, heading), (0.22, -2.95, heading)]
        else:
            # Turn to face MEGA before entering the reach envelope of its flap.
            south = -math.pi / 2
            waypoints = [
                (-1.16, -2.72, south),
                (-1.16, -4.70, south),
                (0.08, -4.70, south),
                (0.08, -8.10, south),
                (0.08, -8.10, -math.pi),
                (0.08, -9.52, -math.pi),
            ]
        for waypoint in waypoints:
            self._station_waypoint(*waypoint)
        self.lock_base()

    def _handoff_plate(self):
        self.dock("handoff")
        s = self.world("/World/Table/Nest/Seat/Bed")
        seat = s[:3, 3].copy()
        seat[2] += 0.5 * np.linalg.norm(s[:3, 2])
        # Align the long axis with world Y, then descend with the fingers
        # outside the short sides so they can open above the nest rim.
        orientation = Rotation.from_euler("z", 180.0, degrees=True)
        seed = [0.278, 0.938, -1.212, 1.428, -0.410, 0.620, -1.158]
        for height in (0.12, 0.045):
            self._carry_check()
            plate = self.world(self.plate)
            offset = np.linalg.inv(plate) @ self.tcp("right")
            target = transform(seat + [0.0, 0.0, height], orientation) @ offset
            self.approach_door("right", target, seed=seed, tol=0.008, rot_tol=0.045)
            seed = None
        self._guide_into_nest(seat, orientation)
        self._carry_check()
        self.grip("right", False)
        retract = self.tcp("right").copy()
        retract[2, 3] += 0.12
        self.approach_door("right", retract, tol=0.012)
        self.ticks(90)
        before = self.world(self.plate)[:3, 3].copy()
        self.ticks(60)
        plate = self.world(self.plate)
        pos = plate[:3, 3]
        touch = any(
            any(self.plate + "/" in a for a in pair) and any("/R1/right_gripper_" in a for a in pair)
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
        joints = [self.dof(f"right_arm_joint{i}") for i in range(1, 8)]
        limits = np.array([lim for _, axis, lim in self.chains["right"] if axis is not None])
        command = np.array([self.dc.get_dof_position(j) for j in joints])
        for clearance in (0.018, 0.010, 0.006, 0.002, 0.0006):
            goal = transform(seat + [0.0, 0.0, clearance], orientation)
            tcp_goal = goal @ np.linalg.inv(self.world(self.plate)) @ self.tcp("right")
            local = np.linalg.inv(self.link("base_link")) @ tcp_goal
            self.record(
                dict(
                    op="move_tcp",
                    hand="right",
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
                links = [self.world(f"/World/{self.actor}/right_arm_link{i}") for i in range(1, 8)]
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

    def ticks(self, n):
        if not getattr(self, "_press_monitor", False):
            return super().ticks(n)
        # Contact can be brief because the spring starts moving the panel immediately.
        for _ in range(n):
            latched = self.latched
            super().ticks(1)
            if any(
                any("/World/Flap/ClearPanel" in p for p in pair)
                and any("/R2/left_gripper_" in p for p in pair)
                for pair in self.contact
            ):
                self._panel_contact_tick = self.tick
            if latched and not self.latched:
                self._confirmed_press = self.tick - self._panel_contact_tick <= 3

    def _press_panel(self):
        self.dock("inlet")
        self.grip("left", True)
        center = self.world("/World/Flap/ClearPanel")[:3, 3].copy()
        center[2] += 0.0375
        direction = [-1.0, 0.0, 0.0]
        # A side-facing grasp keeps the held plate clear on the opposite side.
        # The free fingers are closed to form a pushing surface.
        jaw = [0.0, 0.0, 1.0]
        pre = pose(center + [0.19, 0.0, 0.0], direction, jaw)
        seed = [0.95043, -0.84545, 0.68467, -1.44762, 0.34247, 0.65963, -1.01242]
        self.approach_door("left", pre, seed=seed, tol=0.012)
        if not self.latched or abs(self.angle("Flap", "y")) > 4.0:
            raise Miss("Flap opened while positioning for the press")
        self._confirmed_press = False
        self._panel_contact_tick = -100
        self._press_monitor = True
        try:
            for clearance in np.arange(0.17, -0.025, -0.008):
                goal = pose(center + [clearance, 0.0, 0.0], direction, jaw)
                try:
                    self.approach_door("left", goal, tol=0.008, rot_tol=0.14)
                except Miss:
                    if self.latched:
                        raise
                if not self.latched:
                    break
        finally:
            self._press_monitor = False
        if not self._confirmed_press:
            raise Miss("Latch release from deliberate left-finger contact was not observed")
        # Retreat above the downward/outward sweep of the released panel.
        clear = pose(center + [0.22, 0.0, 0.11], direction, jaw)
        self.approach_door("left", clear, tol=0.02)
        self.ticks(100)
        self._carry_check()
        if self.angle("Flap", "y") < 80.0 or self.latched:
            raise Miss("Flap did not remain open after left-hand retraction")

    def expert(self, i):
        if i not in (3, 5):
            return super().expert(i)
        self.task = i
        self.actor = "R1" if i == 3 else "R2"
        self._carry_check()
        if i == 3:
            self._handoff_plate()
        else:
            self._press_panel()
        self.record(dict(op="done"))
