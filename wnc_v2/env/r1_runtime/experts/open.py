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
    import door_contact as base
    from open_full_light_deep_reach import DeepOpen as cls

    os.environ["R1_PADDLE_EXTRA_MM"] = "26"
    from agent_loop.history import EpisodeHistory
    from experts.collect import Recording, finish
    from fridge_expert import pose

    class Environment(Recording, cls):
        def open_door(self):
            from left_door_push import open_with_left

            return open_with_left(self, options, result)

        def approach_door(self, hand, goal, **kw):
            if hand == "left" and "approach and pinch" in self.phase:
                goal = goal.copy()
                goal[:3, 1:3] *= -1
            return super().approach_door(hand, goal, **kw)

        def move(self, hand, goal, *args, **kw):
            if hand == "left" and "approach and pinch" in self.phase:
                local = np.linalg.solve(self.world("/World/UpperDoor"), goal)
                local[:3, 1:3] *= -1
                if abs(local[0, 3] + 0.551) < 0.0001:
                    local[0, 3] += 0.026
                else:
                    return super().approach_door(
                        hand, self.world("/World/UpperDoor") @ local, seed=options["seed"], tol=0.013
                    )
                return super(cls, self).move(hand, self.world("/World/UpperDoor") @ local, *args, **kw)
            if hand == "left" and self.pulling:
                return self.follow_door(hand, goal, part=base.PADDLE, tol=0.022)
            return super().move(hand, goal, *args, **kw)

        def posture(self, targets):
            arms = {k: v for (k, v) in targets.items() if "_arm_joint" in k}
            if arms:
                super().posture(arms)

        def grip(self, hand, close, part=None):
            if hand == "left" and close and (part == base.PADDLE):
                local = np.linalg.solve(self.world("/World/UpperDoor"), self.tcp(hand))
                self.flipped_ok = local[1, 1] > 0.95
                result["left_jaw_axis_in_door"] = local[:3, 1].tolist()
            return super().grip(hand, close, part)

        def ticks(self, n):
            if not getattr(self, "monitor_right_gripper", False):
                return super().ticks(n)
            for _ in range(n):
                angle = self.angle("UpperDoor", "z")
                super().ticks(1)
                new_angle = self.angle("UpperDoor", "z")
                parts = {
                    path.split("/World/R1/")[1].split("/")[0]
                    for pair in self.contact
                    if any((p.startswith("/World/UpperDoor/") for p in pair))
                    for path in pair
                    if path.startswith("/World/R1/")
                }
                if parts:
                    self.contact_links.update(parts)
                if any((not part.startswith("right_gripper_") or "flange" in part for part in parts)):
                    self.other_contact.update(parts)
                if any((part.startswith("right_gripper_") and "flange" not in part for part in parts)):
                    if self.gripper_onset is None:
                        self.gripper_onset = angle
                    self.gripper_contact_ticks += 1
                    self.gripper_gain += max(0.0, new_angle - angle)
                    self.gripper_speed = max(self.gripper_speed, (new_angle - angle) * 120)

    e = Environment(app, i, case, 3)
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
        result["fixed_bodies"] = [str(prims[k].GetPath()) for k in e.fixed_indices]
        e.previous = None
        e.history = EpisodeHistory()
        e.decisions = []
        e.anchor = e.base_rules._at()
        e.max_base_xy = 0.0
        e.max_base_yaw = 0.0
        torso = e.world("/World/R1/leg_link4")[:3, 2]
        result["torso_forward_pitch_deg"] = float(
            np.degrees(np.arctan2(torso @ e.link("base_link")[:3, 0], torso[2]))
        )
        if abs(result["torso_forward_pitch_deg"] - 12) > 0.5:
            raise Miss("Invalid measured forward lean")
        if policy is not None:
            return policy(e)
        result.update(e.run_task())
        for legacy in ("target_extra_mm", "actual_extra_mm", "door_frame_tcp_x_before_m"):
            result.pop(legacy, None)
        if not getattr(e, "flipped_ok", False):
            raise Miss("Left wrist roll did not reverse at grasp")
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
