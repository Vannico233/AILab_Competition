"""Selected R1 arm-only expert, with the torso fixed at a 12-degree forward lean."""
import json, os, sys, math, traceback
import numpy as np
from env.env import TASK_CONFIG

TASKS = ("open", "retrieve", "close", "handoff")
BODY_DEG = (32.0, 88.0, 68.0, 0.0, 0.0)


def run(app, i, case, policy=None):
    config = TASK_CONFIG[TASKS[i]]
    options = config["options"]
    from scipy.spatial.transform import Rotation
    from env.controller.simulator_core import Miss
    from table_transfer import StableTransfer
    import held_plate_transfer as base
    from outside_wall_transfer import OutsideTransfer as cls
    from agent_loop.history import EpisodeHistory
    from experts.collect import Recording, finish
    from fridge_expert import pose

    class Environment(Recording, cls):
        def present(self, meet):
            meet = meet + 0.065 * self.link("base_link")[:3, 1]
            return super().present(meet)

        def approach_door(self, hand, goal, **kw):
            if hand == "left" and "retract horizontally" in self.phase:
                if not hasattr(self, "release_origin"):
                    self.release_origin = self.tcp(hand).copy()
                distance = np.linalg.norm(goal[:2, 3] - self.release_origin[:2, 3])
                blend = np.clip((distance - 0.045) / 0.085, 0.0, 1.0)
                goal = goal.copy()
                goal[:2, 3] += 0.1 * blend * self.link("base_link")[:2, 1]
                goal[:3, :3] = (
                    Rotation.from_euler("z", options["view_yaw_deg"] * blend, degrees=True).as_matrix()
                    @ goal[:3, :3]
                )
            if hand == "right" and "carry to table" in self.phase and (kw.get("seed") is not None):
                kw.pop("seed")
                start = self.tcp(hand).copy()
                rot = Rotation.from_matrix(goal[:3, :3] @ start[:3, :3].T).as_rotvec()
                steps = max(
                    1,
                    math.ceil(np.linalg.norm(goal[:3, 3] - start[:3, 3]) / 0.018),
                    math.ceil(np.linalg.norm(rot) / 0.06),
                )
                for t in np.linspace(0, 1, steps + 1)[1:]:
                    target = start.copy()
                    target[:3, 3] += t * (goal[:3, 3] - start[:3, 3])
                    target[:3, :3] = Rotation.from_rotvec(t * rot).as_matrix() @ start[:3, :3]
                    super().approach_door(hand, target, **kw)
                    self._carry_check()
                return
            if hand == "left" and "present directly" in self.phase:
                kw["tol"] = 0.015
                kw["rot_tol"] = 0.105
            return super().approach_door(hand, goal, **kw)

        def move(self, hand, goal, *args, **kw):
            return super().move(hand, goal, *args, **kw)

        def posture(self, targets):
            arms = {k: v for (k, v) in targets.items() if "_arm_joint" in k}
            if arms:
                super().posture(arms)

        def grip(self, hand, close, part=None):
            return super().grip(hand, close, part)

        def prepare_exchange(self):
            xy = self.link("base_link")[:2, 3].copy()
            return (xy, float(np.linalg.norm(xy - self.world("/World/Table/Nest/Seat/Bed")[:2, 3])))

        def handoff(self):
            return StableTransfer.handoff(self)

        def dock(self, station):
            if station != "handoff" or not self.both("right", self.plate):
                raise Miss("Missing right-hand plate grasp at table")

    e = Environment(app, i, case, 0)
    result = dict(
        task=TASKS[i],
        passed=False,
        body_deg=BODY_DEG,
        station=config["station_xy_m_yaw_deg"],
        actor="R1",
        active_hand="left",
    )
    try:
        prims = [p for p in e.stage.Traverse() if p.HasAPI(e.P.RigidBodyAPI)]
        e.fixed_indices = [
            k
            for (k, p) in enumerate(prims)
            if str(p.GetPath()).startswith("/World/R1/")
            and (not p.GetName().startswith(("left_arm", "left_gripper", "right_arm", "right_gripper")))
        ]
        e.initial_fixed = np.stack([e.world(str(prims[k].GetPath())) for k in e.fixed_indices])
        e.drift = e.turn = 0.0
        result["initial_head_height_m"] = e.link("head_link2")[2, 3]
        base_pose = e.link("base_link")
        result["measured_station"] = [*base_pose[:2, 3].tolist(),
            float(np.degrees(np.arctan2(base_pose[1, 0], base_pose[0, 0])))]
        result["holder_world_m"] = e.world("/World/Table/Nest/Seat/Bed")[:3, 3].tolist()
        variation = case / "variation.json"
        if variation.is_file():
            changes = json.loads(variation.read_text())["changes"]
            expected = np.asarray(result["station"][:2]) + [changes["robot_world_x_m"], changes["robot_world_y_m"]]
            if np.linalg.norm(base_pose[:2, 3] - expected) > 0.001:
                raise Miss("Robot did not reach the sampled initial position")
        result["fixed_bodies"] = [str(prims[k].GetPath()) for k in e.fixed_indices]
        e.previous = None
        e.history = EpisodeHistory()
        e.decisions = []
        torso = e.world("/World/R1/leg_link4")[:3, 2]
        result["torso_forward_pitch_deg"] = float(
            np.degrees(np.arctan2(torso @ e.link("base_link")[:3, 0], torso[2]))
        )
        if abs(result["torso_forward_pitch_deg"] - 12) > 0.5:
            raise Miss("Invalid measured forward lean")
        if policy is not None:
            e.reset_grasp()
            return policy(e)
        result.update(e.run_task())
        result["arm_decisions"] = len(e.actions)
        if e.drift > 0.001 or e.turn > 0.1:
            raise Miss("Non-arm rigid body drift exceeded verification tolerance")
        result["passed"] = True
    except Exception as exc:
        if policy is not None:
            raise
        result.update(reason=str(exc), trace=traceback.format_exc())
    finally:
        try:
            if policy is None:
                finish(e, case, result)
        finally:
            e.close()
    return result
