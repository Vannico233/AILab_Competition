"""Transfer the plate in the aisle before the right-hand table approach."""
import math
import sys
import numpy as np
from scipy.spatial.transform import Rotation

from held_plate_transfer import Miss, pose, StationRules
from side_grasp_transfer import SideHeldExpert


class TransferExpert(SideHeldExpert):
    def reset_grasp(self):
        self.receive_posture = {
            f"right_arm_joint{i}": math.radians(
                self.stage.GetPrimAtPath(f"/World/R1/joints/right_arm_joint{i}")
                .GetAttribute("drive:angular:physics:targetPosition")
                .Get()
            )
            for i in range(1, 8)
        }
        super().reset_grasp()

    def dock(self, station):
        if self.carry_hand != "right" or not self.both("right", self.plate):
            raise Miss("Table approach requires a verified right-hand grasp")
        self.base_rules.run("approach_after_transfer", lambda: self.base_rules.park(0.22, -2.95, -86.0))

    def grip(self, hand, close, part=None):
        if getattr(self, "active", False) and hand == "right" and not close and self.carry_hand == "right":
            self.carry = False
        return super().grip(hand, close, part)

    def handoff(self):
        self.mark("Left hand / turn in place with side-held plate")
        x, y = self.link("base_link")[:2, 3]
        self.base_rules.run("turn_in_aisle", lambda: self.base_rules.park(x, y, -86.0))
        self.ticks(60)
        self._carry_check()
        self.exchange_xy = self.link("base_link")[:2, 3].copy()
        bed_xy = self.world("/World/Table/Nest/Seat/Bed")[:2, 3]
        self.exchange_distance = float(np.linalg.norm(self.exchange_xy - bed_xy))
        if self.exchange_distance < 1.8:
            raise Miss("Exchange point too close to the table holder")
        base = self.link("base_link")
        meet = (base @ np.array([0.46, 0.00, 0.0, 1.0]))[:3]
        meet[2] = 0.92
        self.mark("Right hand / above the aisle exchange point")
        self.wrist = "right"
        self.posture(self.receive_posture)
        self.grip("right", False)
        top = self.tcp("right").copy()
        top[:3, 3] = meet + [0, 0, 0.15]
        self.approach_door("right", top, tol=0.010)
        self.wrist = "left"
        self.mark("Left hand / present side-held plate")
        jaw = top[:3, 1].copy()
        jaw[2] = 0.0
        jaw /= np.linalg.norm(jaw)
        plate = self.world(self.plate)
        if np.dot(jaw, plate[:3, 0]) < 0:
            jaw = -jaw
        up = np.array([0.0, 0.0, 1.0])
        orient = Rotation.from_matrix(np.column_stack((jaw, np.cross(up, jaw), up)))
        self.approach_nest(meet - [0.0, 0.0, 0.045], orient)
        self.mark("Right hand / receive with a top grasp")
        self.wrist = "right"
        for height in (0.090, 0.065, 0.049):
            top[:3, 3] = self.world(self.plate)[:3, 3] + [0, 0, height]
            self.approach_door("right", top, tol=0.004, rot_tol=0.06)
        self.record(dict(op="gripper", hand="right", state="close"))
        joint = self.dof("right_gripper_joint")
        for value in np.linspace(0.02, 0.97, 50):
            self.dc.set_dof_position_target(joint, float(value))
            self.ticks(8)
            if self.both("right", self.plate):
                self.dc.set_dof_position_target(joint, max(0.78, float(value)))
                self.ticks(36)
                if self.both("right", self.plate):
                    break
        else:
            raise Miss("Top fingers failed to establish a two-finger grasp")
        self.carry_hand = "right"
        self.wrist = "left"
        self.mark("Left hand / release into top grip")
        self.grip("left", False)
        self.approach_door("left", self.release_target(), tol=0.012)
        self._carry_check()
        self.wrist = "right"
        self.ticks(60)
        self._carry_check()
        drift = float(np.linalg.norm(self.link("base_link")[:2, 3] - self.exchange_xy))
        left_clearance = float(np.linalg.norm(self.tcp("left")[:3, 3] - self.world(self.plate)[:3, 3]))
        if drift > 0.025 or left_clearance < 0.10 or self.both("left", self.plate):
            raise Miss("Stationary transfer and left-hand clearance were not verified")
        self.mark("Right hand / carry, seat and release")
        StationRules._handoff_plate(self)
        pos = self.world(self.plate)[:3, 3]
        bed = self.world("/World/Table/Nest/Seat/Bed")
        clear = min(np.linalg.norm(self.tcp(h)[:3, 3] - pos) for h in ("right", "left"))
        if clear < 0.10:
            raise Miss("Grippers did not withdraw after seating")
        return dict(
            two_hand_transfer=True,
            exchange_to_holder_m=self.exchange_distance,
            exchange_base_drift_m=drift,
            xy_error_m=np.linalg.norm(pos[:2] - bed[:2, 3]),
            clearance_m=clear,
        )

    def _guide_into_nest(self, seat, orientation):
        return StationRules._guide_into_nest(self, seat, orientation)
