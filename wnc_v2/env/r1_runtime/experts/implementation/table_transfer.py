"""Task 4: present directly, verify top grasp, open, retract level, then dock."""
import sys
import numpy as np
from scipy.spatial.transform import Rotation

from turn_then_transfer import TransferExpert
from held_plate_transfer import Miss, StationRules, pose


class StableTransfer(TransferExpert):
    def present(self, meet):
        self.wrist = "left"
        self.mark("Left hand / present directly at exchange height")
        start = self.tcp("left").copy()
        delta = meet - self.world(self.plate)[:3, 3]
        # The exchange point can be reached directly from the side-carry pose.
        # Keep the wrist orientation and never command a lower waypoint.
        delta[2] = max(0.0, delta[2])
        steps = max(1, int(np.ceil(np.linalg.norm(delta) / 0.020)))
        for i in range(1, steps + 1):
            target = start.copy()
            target[:3, 3] += delta * (i / steps)
            self.approach_door("left", target, tol=0.008, rot_tol=0.08)
            self._carry_check()

    def stable_top_grasp(self, ticks, reference=None):
        """Require continuous paired contact and a nearly fixed plate-in-hand pose."""
        start = reference
        for _ in range(ticks):
            self.ticks(1)
            if not self.both("right", self.plate):
                raise Miss("Right gripper lost paired contact during " + self.phase)
            relative = np.linalg.solve(self.tcp("right"), self.world(self.plate))
            if start is None:
                start = relative
            shift = np.linalg.norm(relative[:3, 3] - start[:3, 3])
            angle = Rotation.from_matrix(start[:3, :3].T @ relative[:3, :3]).magnitude()
            if shift > 0.003 or angle > np.deg2rad(4.0):
                raise Miss(f"Plate slipped during {self.phase}: {shift:.4f} m, {np.rad2deg(angle):.1f} deg")
        return start

    def prepare_exchange(self):
        self.mark("Left hand / turn in place")
        x, y = self.link("base_link")[:2, 3]
        self.base_rules.run("turn_in_aisle", lambda: self.base_rules.park(x, y, -86.0))
        self.ticks(60)
        self._carry_check()
        base = self.link("base_link")
        exchange_xy = base[:2, 3].copy()
        bed = self.world("/World/Table/Nest/Seat/Bed")
        distance = np.linalg.norm(exchange_xy - bed[:2, 3])
        if distance < 1.8:
            raise Miss("Exchange point too close to the table holder")
        return exchange_xy, distance

    def handoff(self):
        exchange_xy, distance = self.prepare_exchange()
        base = self.link("base_link")
        bed = self.world("/World/Table/Nest/Seat/Bed")
        meet = (base @ np.array([0.46, 0.0, 0.0, 1.0]))[:3]
        meet[2] = max(0.92, self.world(self.plate)[2, 3])

        self.mark("Right hand / wait above exchange point")
        self.wrist = "right"
        self.posture(self.receive_posture)
        self.grip("right", False)
        ready = self.tcp("right").copy()
        ready[:3, 3] = meet + [0.0, 0.0, 0.15]
        self.approach_door("right", ready, tol=0.010)
        self.present(meet)

        self.wrist = "right"
        self.mark("Right hand / approach from above")
        plate = self.world(self.plate)
        jaw = plate[:3, 0].copy()
        if jaw @ ready[:3, 1] < 0:
            jaw *= -1
        for height in (0.095, 0.070, 0.049):
            target = pose(self.world(self.plate)[:3, 3] + [0.0, 0.0, height], [0.0, 0.0, -1.0], jaw)
            self.approach_door("right", target, tol=0.004, rot_tol=0.06)
        self.mark("Right hand / close and verify stable grasp")
        joint = self.dof("right_gripper_joint")
        self.record(dict(op="gripper", hand="right", state="close"))
        for value in np.linspace(0.02, 0.97, 50):
            self.dc.set_dof_position_target(joint, float(value))
            self.ticks(8)
            if self.both("right", self.plate):
                self.dc.set_dof_position_target(joint, max(0.80, float(value)))
                self.ticks(24)
                if self.both("right", self.plate):
                    break
        else:
            raise Miss("Right gripper did not establish a two-finger top grasp")
        reference = self.stable_top_grasp(60)
        self.carry_hand = "right"
        self.wrist = "left"
        self.mark("Left gripper / open with arm stationary")
        self.grip("left", False)
        self.stable_top_grasp(60, reference)

        self.mark("Left arm / retract horizontally with gripper open")
        anchor = self.tcp("left").copy()
        axis = anchor[:2, 0]
        norm = np.linalg.norm(axis)
        if norm < 0.85:
            raise Miss("Side-gripper withdrawal direction is not horizontal")
        for length in (0.010, 0.025, 0.045, 0.075, 0.110, 0.145):
            target = anchor.copy()
            target[:2, 3] -= length * axis / norm
            self.approach_door("left", target, tol=0.005, rot_tol=0.09)
            self.stable_top_grasp(6, reference)
        self.stable_top_grasp(60, reference)
        clear = np.linalg.norm(self.tcp("left")[:3, 3] - self.world(self.plate)[:3, 3])
        touching = any(
            any("/R1/left_gripper_" in p for p in pair) and any(self.plate + "/" in p for p in pair)
            for pair in self.contact
        )
        drift = np.linalg.norm(self.link("base_link")[:2, 3] - exchange_xy)
        if touching or clear < 0.10 or drift > 0.025:
            raise Miss("Left hand did not clear the plate at the stationary exchange")

        self.wrist = "right"
        self.mark("Right hand / carry to table, seat and release")
        StationRules._handoff_plate(self)
        pos = self.world(self.plate)[:3, 3]
        gap = min(np.linalg.norm(self.tcp(h)[:3, 3] - pos) for h in ("left", "right"))
        if gap < 0.10:
            raise Miss("Grippers did not withdraw after seating")
        return dict(
            two_hand_transfer=True,
            exchange_to_holder_m=distance,
            exchange_base_drift_m=drift,
            left_clearance_before_drive_m=clear,
            xy_error_m=np.linalg.norm(pos[:2] - bed[:2, 3]),
            clearance_m=gap,
        )
