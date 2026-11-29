"""Closed-loop planar parking and arm tracking for the independent fridge-door expert."""
import math
import json
import numpy as np
from scipy.spatial.transform import Rotation
from env.controller.simulator_core import Miss


class DoorControl:
    def lock_base(self):
        """Engage planar station keeping at the measured parked pose."""
        m = self.link("base_link")
        self.parked = (m[:2, 3].copy(), math.atan2(m[1, 0], m[0, 0]))
        self.park_body = self.dc.get_articulation_root_body(self.arts[self.actor])
        self.park_drift_m = 0.0

    def unlock_base(self):
        self.parked = None

    def ticks(self, n):
        if getattr(self, "parked", None) is None:
            return super().ticks(n)
        while n:
            m = self.link("base_link")
            target, yaw = self.parked
            delta = target - m[:2, 3]
            self.park_drift_m = max(self.park_drift_m, float(np.linalg.norm(delta)))
            xy = np.clip(12.0 * delta, -0.26, 0.26)
            angle = yaw - math.atan2(m[1, 0], m[0, 0])
            wz = np.clip(12.0 * math.atan2(math.sin(angle), math.cos(angle)), -0.70, 0.70)
            linear = self.dc.get_rigid_body_linear_velocity(self.park_body)
            angular = self.dc.get_rigid_body_angular_velocity(self.park_body)
            self.dc.set_rigid_body_linear_velocity(
                self.park_body, (float(xy[0]), float(xy[1]), float(linear.z))
            )
            self.dc.set_rigid_body_angular_velocity(
                self.park_body, (float(angular.x), float(angular.y), float(wz))
            )
            step = min(3, n)
            super().ticks(step)
            n -= step

    def diagnostic(self, hand="left"):
        m = self.link("base_link")
        tcp = self.tcp(hand)
        hs = [self.dof(f"{hand}_arm_joint{i}") for i in range(1, 8)]
        q = [self.dc.get_dof_position(h) for h in hs]
        collisions = [p for p in self.contact if any(f"/{self.actor}/{hand}_" in k for k in p)]
        return dict(
            tick=self.tick,
            base=m[:3, 3].round(4).tolist(),
            yaw_deg=round(math.degrees(math.atan2(m[1, 0], m[0, 0])), 2),
            tcp=tcp[:3, 3].round(4).tolist(),
            q=np.round(q, 4).tolist(),
            last_q_target=getattr(self, "door_joint_target", None),
            brake_peak_m=round(getattr(self, "park_drift_m", 0.0), 4),
            door_deg=round(self.angle("UpperDoor", "z"), 3),
            finger_contacts=collisions[:12],
        )

    def approach_door(self, hand, goal, seed=None, tol=0.012, rot_tol=0.16):
        return self._track_door(hand, goal, seed, tol, rot_tol, None)

    def follow_door(self, hand, goal, part="/World/UpperDoor/Handle/Paddle", tol=0.022):
        return self._track_door(hand, goal, None, tol, 0.23, part)

    def _track_door(self, hand, goal, seed, tol, rot_tol, part):
        local = np.linalg.inv(self.link("base_link")) @ goal
        self.record(
            dict(
                op="move_tcp",
                hand=hand,
                xyz=local[:3, 3].round(5).tolist(),
                quat_xyzw=Rotation.from_matrix(local[:3, :3]).as_quat().round(5).tolist(),
            )
        )
        hs = [self.dof(f"{hand}_arm_joint{i}") for i in range(1, 8)]
        limits = np.asarray([limits for _, axis, limits in self.chains[hand] if axis is not None])
        path = f"/World/{self.actor}/{hand}_arm_link"

        def actual():
            return np.array([self.dc.get_dof_position(h) for h in hs])

        def command(q):
            q = np.clip(q, limits[:, 0] + 1e-5, limits[:, 1] - 1e-5)
            self.door_joint_target = q.round(4).tolist()
            for h, v in zip(hs, q):
                self.dc.set_dof_position_target(h, float(v))

        if seed is not None:
            q0 = actual()
            delta = np.asarray(seed) - q0
            for u in np.linspace(0.0, 1.0, max(3, math.ceil(np.max(abs(delta)) / 0.05)))[1:]:
                command(q0 + (u * u * (3.0 - 2.0 * u)) * delta)
                self.ticks(7)
            self.ticks(25)
        previous = actual()
        converged = missing_contact = 0
        for k in range(180):
            tcp = self.tcp(hand)
            dxyz = goal[:3, 3] - tcp[:3, 3]
            dangle = Rotation.from_matrix(goal[:3, :3] @ tcp[:3, :3].T).as_rotvec()
            pos_error = np.linalg.norm(dxyz)
            rot_error = np.linalg.norm(dangle)
            converged = converged + 1 if pos_error <= tol and rot_error <= rot_tol else 0
            if part:
                missing_contact = 0 if self.both(hand, part) else missing_contact + 1
                if missing_contact >= 4:
                    raise Miss("Door paddle lost: " + json.dumps(self.diagnostic(hand)))
            if converged >= 2:
                return
            # Revolute axes are +Z in the seven USD arm link frames. Use the actual
            # articulated link frames to include base and torso motion in every update.
            links = [self.world(path + str(i)) for i in range(1, 8)]
            axes = np.array([x[:3, 2] / np.linalg.norm(x[:3, 2]) for x in links])
            origins = np.array([x[:3, 3] for x in links])
            jac = np.vstack([np.cross(axes, tcp[:3, 3] - origins).T, 0.23 * axes.T])
            err = np.r_[
                dxyz * min(1.0, 0.045 / max(1e-8, pos_error)),
                0.23 * dangle * min(1.0, 0.18 / max(1e-8, rot_error)),
            ]
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.0016 * np.eye(6), err)
            dq *= min(1.0, 0.14 / max(1e-8, np.max(abs(dq))))
            q = actual()
            # A bounded retained position error lets the drives carry static loads.
            lead = np.clip(previous - q, -0.08, 0.08) * 0.55
            previous = np.clip(q + lead + dq, limits[:, 0] + 1e-5, limits[:, 1] - 1e-5)
            command(previous)
            self.ticks(8)
        print("DOOR_CONTROL_STOP", json.dumps(self.diagnostic(hand)), flush=True)
        raise Miss(f"{hand} servo missed by {pos_error:.3f} m / {math.degrees(rot_error):.1f} deg")
