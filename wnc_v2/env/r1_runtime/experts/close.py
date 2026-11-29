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
    import held_plate_close as base
    from side_grasp_close import SideHeldExpert as cls
    from agent_loop.history import EpisodeHistory
    from experts.collect import Recording, finish
    from fridge_expert import pose

    class Environment(Recording, cls):
        def reset_plate_pose(self):
            (axes, center) = super().reset_plate_pose()
            center = center - 0.035 * axes[:, 1]
            return (axes, center)

        def reset_grasp(self):
            base.Expert.reset_grasp(self)
            local = np.linalg.solve(self.world(self.plate), self.tcp("left"))
            if local[1, 0] < 0.96 or abs(local[1, 3] + 0.043) > 0.018:
                raise Miss("Invalid initial side grasp")
            self._carry_check()

        def approach_door(self, hand, goal, **kw):
            if hand == "left" and (not self.active) and ("seed" in kw):
                goal = goal.copy()
                goal[2, 3] = 0.93
            if hand == "right" and "withdraw after closing" in self.phase:
                goal = self.tcp(hand).copy()
                goal[:3, 3] += [0, -0.08, 0.045]
            return super().approach_door(hand, goal, **kw)

        def move(self, hand, goal, *args, **kw):
            if hand == "right" and "approach door" in self.phase:
                return self.approach_door(hand, goal, seed=options["seed"], tol=0.017)
            return super().move(hand, goal, *args, **kw)

        def posture(self, targets):
            arms = {k: v for (k, v) in targets.items() if "_arm_joint" in k}
            if arms:
                super().posture(arms)

        def grip(self, hand, close, part=None):
            return super().grip(hand, close, part)

    Environment.fixed_support_until_pinch = True
    Environment.reset_preload = 1.1
    e = Environment(app, i, case, 0)
    result = dict(
        task=TASKS[i],
        passed=False,
        body_deg=BODY_DEG,
        station=config["station_xy_m_yaw_deg"],
        actor="R1",
        active_hand="right",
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
