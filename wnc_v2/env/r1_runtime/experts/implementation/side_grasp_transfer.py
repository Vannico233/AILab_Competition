"""Independent side-held R1 door-close and direct table-placement experts."""
import sys

import numpy as np

from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from held_plate_transfer import Expert, Miss, pose, transform


class SideHeldExpert(Expert):
    place_hand = "left"
    reset_preload = 1.65  # Match the final shelf-retrieval finger target.

    def reset_plate_pose(self):
        base = self.link("base_link")
        forward = base[:3, 0].copy()
        forward[2] = 0.0
        forward /= np.linalg.norm(forward)
        up = np.array([0.0, 0.0, 1.0])
        left = np.cross(up, forward)
        tip = base[:3, 3] + 0.47 * forward + 0.24 * left
        tip[2] = 1.14 if self.task == 2 else 0.89
        self.approach_door(
            "left",
            pose(tip, forward, left),
            seed=[0.5417, -1.0606, -0.1979, -1.247, -0.5954, 0.0624, -0.1098],
            tol=0.012,
        )
        tip = self.tcp("left")[:3, 3]
        # Retrieval aligns TCP X with plate Y and TCP Y with negative plate X.
        axes = np.column_stack((-left, forward, up))
        return axes, tip + 0.078 * forward - 0.027 * up

    def reset_grasp(self):
        super().reset_grasp()
        plate = self.world(self.plate)
        tip = self.tcp("left")
        offset = np.linalg.solve(plate, tip)[:3, 3]
        if (
            tip[:3, 0] @ plate[:3, 1] < 0.97
            or abs(offset[0]) > 0.040
            or abs(offset[1] + 0.078) > 0.012
            or abs(offset[2] - 0.027) > 0.015
        ):
            raise Miss(f"Side grasp differs from retrieval geometry: {offset}")
        self.mark("Start / left fingers holding plate from the side")

    def approach_door(self, hand, goal, **kwargs):
        if not (self.task == 2 and self.pushing and hand == "right"):
            return super().approach_door(hand, goal, **kwargs)
        local = np.linalg.solve(self.link("base_link"), goal)
        self.record(
            dict(
                op="move_tcp",
                hand=hand,
                xyz=local[:3, 3].tolist(),
                quat_xyzw=Rotation.from_matrix(local[:3, :3]).as_quat().tolist(),
            )
        )
        joints = [self.dof(f"right_arm_joint{i}") for i in range(1, 8)]
        limits = np.array([lim for _, axis, lim in self.chains[hand] if axis is not None])
        start_angle = self.angle("UpperDoor", "z")
        for _ in range(100):
            tip = self.tcp(hand)
            delta = goal[:3, 3] - tip[:3, 3]
            angle = Rotation.from_matrix(goal[:3, :3] @ tip[:3, :3].T).as_rotvec()
            if (np.linalg.norm(delta) <= 0.010 and np.linalg.norm(angle) < 0.14) or start_angle - self.angle(
                "UpperDoor", "z"
            ) > 1.5:
                return
            links = [self.world(f"/World/{self.actor}/right_arm_link{i}") for i in range(1, 8)]
            axes = np.array([link[:3, 2] for link in links])
            origins = np.array([link[:3, 3] for link in links])
            jac = np.vstack((np.cross(axes, tip[:3, 3] - origins).T, 0.23 * axes.T))
            q = np.array([self.dc.get_dof_position(j) for j in joints])
            q = np.clip(q, limits[:, 0] + 0.0002, limits[:, 1] - 0.0002)
            bounds = (
                np.maximum(-0.09, limits[:, 0] + 0.0001 - q),
                np.minimum(0.09, limits[:, 1] - 0.0001 - q),
            )
            step = lsq_linear(
                np.vstack((jac, 0.025 * np.eye(7))), np.r_[delta, 0.23 * angle, np.zeros(7)], bounds=bounds
            ).x
            for joint, value in zip(joints, q + step):
                self.dc.set_dof_position_target(joint, float(value))
            self.ticks(8)
        raise Miss(f"Right hand stalled at door angle {self.angle('UpperDoor', 'z'):.2f}")

    def approach_nest(self, seat, orientation):
        # Keep the loaded wrist on its current IK branch. Approach above the
        # rim, correcting from the measured plate after each small increment.
        for height in (0.12, 0.045):
            goal = seat + [0.0, 0.0, height]
            for _ in range(65):
                self._carry_check()
                plate = self.world(self.plate)
                delta = goal - plate[:3, 3]
                measured = Rotation.from_matrix(plate[:3, :3])
                angle = (orientation * measured.inv()).as_rotvec()
                distance, radians = np.linalg.norm(delta), np.linalg.norm(angle)
                if distance < 0.008 and radians < 0.045:
                    break
                position = plate[:3, 3] + delta * min(1.0, 0.018 / max(distance, 1e-8))
                turn = Rotation.from_rotvec(angle * min(1.0, 0.08 / max(radians, 1e-8)))
                target = transform(position, turn * measured) @ np.linalg.solve(
                    plate, self.tcp(self.place_hand)
                )
                self.approach_door(self.place_hand, target, tol=0.004, rot_tol=0.035)
            else:
                raise Miss(f"Loaded side approach stalled at {distance:.3f} m / {radians:.3f} rad")

    def _guide_into_nest(self, seat, orientation):
        # Center at the rim, then lower in short increments so the nest can
        # support the plate before the side fingers open.
        joints = [self.dof(f"{self.place_hand}_arm_joint{i}") for i in range(1, 8)]
        limits = np.array([lim for _, axis, lim in self.chains[self.place_hand] if axis is not None])
        for height in (0.022, 0.012, 0.0085, 0.0065, 0.0045, 0.0025, 0.0010):
            goal = transform(seat + [0.0, 0.0, height], orientation)
            target = np.linalg.solve(
                self.link("base_link"),
                goal @ np.linalg.solve(self.world(self.plate), self.tcp(self.place_hand)),
            )
            self.record(
                dict(
                    op="move_tcp",
                    hand=self.place_hand,
                    xyz=target[:3, 3].tolist(),
                    quat_xyzw=Rotation.from_matrix(target[:3, :3]).as_quat().tolist(),
                )
            )
            integral = np.zeros(6)
            stable = 0
            for _ in range(300):
                self._carry_check()
                plate = self.world(self.plate)
                error = np.r_[
                    goal[:3, 3] - plate[:3, 3],
                    0.22 * (orientation * Rotation.from_matrix(plate[:3, :3]).inv()).as_rotvec(),
                ]
                aligned = (
                    max(abs(error[:2])) < 0.00035 and abs(error[2]) < 0.0006 and max(abs(error[3:])) < 0.0013
                )
                stable = stable + 1 if aligned else 0
                if stable >= 6:
                    break
                integral = np.clip(integral + 0.10 * error, -0.015, 0.015)
                links = [
                    self.world(f"/World/{self.actor}/{self.place_hand}_arm_link{i}") for i in range(1, 8)
                ]
                axes = np.array([link[:3, 2] for link in links])
                origins = np.array([link[:3, 3] for link in links])
                jac = np.vstack((np.cross(axes, plate[:3, 3] - origins).T, 0.22 * axes.T))
                q = np.array([self.dc.get_dof_position(j) for j in joints])
                dq = jac.T @ np.linalg.solve(
                    jac @ jac.T + 0.0003 * np.eye(6), np.clip(error + integral, -0.012, 0.012)
                )
                command = np.clip(q + np.clip(dq, -0.07, 0.07), limits[:, 0] + 0.0001, limits[:, 1] - 0.0001)
                for j, value in zip(joints, command):
                    self.dc.set_dof_position_target(j, float(value))
                self.ticks(5)
            else:
                raise Miss(f"Plate failed to align above nest at {height}: {error}")

    def release_target(self):
        tip = self.tcp("left").copy()
        tip[:3, 3] -= 0.14 * tip[:3, 0]
        return tip
