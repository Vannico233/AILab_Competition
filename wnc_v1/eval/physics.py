"""Privileged physical checks for evaluation. Only observe() supplies model inputs."""
import numpy as np
from scipy.spatial.transform import Rotation

from env.env import ArmEnvironment

PADDLE = "/World/UpperDoor/Handle/Paddle"
BED = "/World/Table/Nest/Seat/Bed"


class Evaluation(ArmEnvironment):
    def __init__(self, e, task, folder):
        super().__init__(e, task, folder)
        self.plate0 = e.world(e.plate)[:3, 3].copy()
        self.fixed = [(p, e.world(p)) for p in self.fixed_paths()]
        self.drift = self.turn = self.right_drift = 0.0
        self.right0 = self.right_joints()
        self.release_angle = None
        self.push_gain = 0.0
        self.right_push = self.left_push = self.pinch_ticks = self.top_ticks = 0
        self.rolled = self.side_grasp = self.transferred = self.left_clear = False
        self.left_lost = self.bad_door_contact = False
        self.ticking = e.ticks
        e.ticks = self.ticks

    def fixed_paths(self):
        for p in self.e.stage.GetPrimAtPath("/World/R1").GetChildren():
            if p.HasAPI(self.e.P.RigidBodyAPI) and not p.GetName().startswith(
                ("left_arm", "left_gripper", "right_arm", "right_gripper")
            ):
                yield str(p.GetPath())

    def right_joints(self):
        return np.array([self.e.dc.get_dof_position(self.e.dof(f"right_arm_joint{i}")) for i in range(1, 8)])

    def ticks(self, count):
        e = self.e
        for _ in range(count):
            before = e.angle("UpperDoor", "z")
            self.ticking(1)
            for path, baseline in self.fixed:
                now = e.world(path)
                self.drift = max(self.drift, np.linalg.norm(now[:3, 3] - baseline[:3, 3]))
                self.turn = max(
                    self.turn, np.degrees(Rotation.from_matrix(now[:3, :3] @ baseline[:3, :3].T).magnitude())
                )
            if self.task == "open":
                self.right_drift = max(
                    self.right_drift, np.degrees(abs(self.right_joints() - self.right0)).max()
                )
                paired = e.both("left", PADDLE)
                self.pinch_ticks = self.pinch_ticks + 1 if paired else 0
                if self.pinch_ticks >= 24:
                    self.rolled |= np.linalg.solve(e.world("/World/UpperDoor"), e.tcp("left"))[1, 1] > 0.95
                if self.release_angle is not None and e.door_touch("left") and not paired:
                    self.left_push += 1
                    self.push_gain += max(0.0, e.angle("UpperDoor", "z") - before)
                for pair in e.contact:
                    if any("/World/UpperDoor/" in p for p in pair):
                        self.bad_door_contact |= any(
                            "/World/R1/" in p and "/left_gripper_" not in p for p in pair
                        )
            elif self.task == "retrieve":
                e.shelf_guard.capture()
                if e.both("left", e.plate):
                    self.side_grasp |= abs(e.tcp("left")[2, 0]) < 0.35
            elif self.task == "close":
                self.left_lost |= not e.both("left", e.plate)
                self.right_push += int(e.door_touch("right") and e.angle("UpperDoor", "z") < before)
            else:
                top = e.both("right", e.plate) and e.tcp("right")[2, 0] < -0.85
                self.top_ticks = self.top_ticks + 1 if top else 0
                left_holds = e.both("left", e.plate)
                if not self.transferred and not left_holds:
                    self.left_lost = True
                if self.transferred and not left_holds and e.both("right", e.plate):
                    self.left_clear |= np.linalg.norm(e.tcp("left")[:3, 3] - e.world(e.plate)[:3, 3]) >= 0.10

    def execute(self, action):
        e = self.e
        if self.task in ("open", "retrieve") and (
            action.get("hand") == "right" or any(j.startswith("right_") for j in action.get("targets", {}))
        ):
            raise ValueError("This task uses the left arm only")
        if action == {"op": "gripper", "hand": "left", "state": "open"}:
            if self.task == "open" and e.both("left", PADDLE):
                self.release_angle = e.angle("UpperDoor", "z")
            if self.task == "handoff" and self.top_ticks >= 18 and e.both("left", e.plate):
                self.transferred = True
        super().execute(action)

    def outcome(self):
        e = self.e
        e.ticks(160 if self.task == "open" else 90)
        first_angle = e.angle("UpperDoor", "z")
        before = e.world(e.plate)[:3, 3].copy()
        e.ticks(100 if self.task == "open" else 60)
        plate = e.world(e.plate)
        pos = plate[:3, 3]
        angle = e.angle("UpperDoor", "z")
        checks = dict(body_fixed=self.drift <= 0.001 and self.turn <= 0.1)
        if self.task == "open":
            checks.update(
                rolled_grasp=self.rolled,
                pull=self.release_angle is not None and 36 <= self.release_angle <= 44,
                pushed=self.left_push >= 8 and self.push_gain >= 15,
                right_still=self.right_drift < 0.75,
                clear=not self.bad_door_contact and not e.door_touch("left"),
                open_at_rest=angle > 90 and abs(angle - first_angle) <= 1,
            )
        elif self.task == "retrieve":
            audit = e.shelf_guard.finish(self.folder)
            checks.update(
                side_grasp=self.side_grasp and e.both("left", e.plate),
                lifted=pos[2] - self.plate0[2] > 0.035,
                withdrawn=pos[1] < -0.08,
                shelf_clear=audit["margin_violations"] == audit["contact_ticks"] == 0
                and audit["shelf_transform_drift"] <= 1e-6,
            )
        elif self.task == "close":
            checks.update(
                plate_retained=not self.left_lost and e.both("left", e.plate),
                closed=abs(angle) < 4,
                pushed=self.right_push > 0,
                clear=not e.door_touch("right"),
            )
        else:
            bed = e.world(BED)
            seat = bed[:3, 3].copy()
            seat[2] += 0.5 * np.linalg.norm(bed[:3, 2])
            gap = min(np.linalg.norm(e.tcp(h)[:3, 3] - pos) for h in ("left", "right"))
            touching = any(
                any(e.plate + "/" in p for p in pair) and any("/R1/" in p for p in pair) for pair in e.contact
            )
            checks.update(
                transferred=self.transferred and not self.left_lost,
                left_withdrawn=self.left_clear,
                aligned=np.linalg.norm(pos[:2] - seat[:2]) <= 0.005 and abs(pos[2] - seat[2]) <= 0.002,
                seated=abs(plate[1, 1]) >= 0.99 and plate[2, 2] >= 0.999,
                stable=np.linalg.norm(pos - before) <= 0.002,
                clear=gap >= 0.10 and not touching,
            )
        checks = {k: bool(v) for k, v in checks.items()}
        return dict(
            passed=all(checks.values()),
            checks=checks,
            door_deg=float(angle),
            fixed_drift_m=float(self.drift),
            fixed_rotation_deg=float(self.turn),
        )
