"""Selected R1 arm-only expert, with the torso fixed at a 12-degree forward lean."""
import json, os, sys, math, traceback
import numpy as np
from env.env import TASK_CONFIG

TASKS = ("open", "retrieve", "close", "handoff")
BODY_DEG = (32.0, 88.0, 68.0, 0.0, 0.0)


def audit(e, case, result):
    guard = e.shelf_guard
    # Transform every mesh into the plate frame at that physics step.
    relative = np.linalg.inv(np.asarray(e.plate_poses))[:, None] @ np.asarray(guard.frames)
    solid = guard.audit(relative, np.asarray(guard.ticks), margin=0.,
        box=(np.eye(3), np.array([0., 0., .02145]), np.array([.0406,.0604,.01935])))
    result["plate_penetrating_ticks"] = solid["intersecting_tick_count"]
    result["first_plate_intersections"] = solid["first_intersections"]
    result["plate_ticks_checked"] = len(guard.ticks)
    result["shelf_audit"] = guard.finish(case)
    return result["shelf_audit"]


def run(app, i, case, policy=None):
    config = TASK_CONFIG[TASKS[i]]
    options = config["options"]
    from scipy.spatial.transform import Rotation
    from env.controller.simulator_core import Miss
    import fridge_expert as base

    cls = base.Expert
    from agent_loop.history import EpisodeHistory
    from experts.collect import Recording, finish
    from fridge_expert import pose

    class Environment(Recording, cls):
        def both(self, hand, part):
            from outside_wall_transfer import OutsideTransfer
            if part == self.plate:
                return OutsideTransfer.both(self, hand, part)
            return super().both(hand, part)

        def ticks(self, n):
            if not hasattr(self, "shelf_guard") or not self.active:
                return super().ticks(n)
            for _ in range(n):
                super().ticks(1)
                self.shelf_guard.capture()
                self.plate_poses.append(self.world(self.plate))

        def approach_door(self, hand, goal, **kw):
            if kw.get("seed") is not None and hand == "left":
                goal = goal.copy()
                goal[1, 3] = options["entry"]
                goal[2, 3] += options.get("prelift", 0.0)
                kw["seed"] = options["seed"]
            return super().approach_door(hand, goal, **kw)

        def move(self, hand, goal, *args, **kw):
            return super().move(hand, goal, *args, **kw)

        def posture(self, targets):
            arms = {k: v for (k, v) in targets.items() if "_arm_joint" in k}
            if arms:
                super().posture(arms)

        def grip(self, hand, close, part=None):
            return super().grip(hand, close, part)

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

        def advance(rule):
            plate = e.world(e.plate)
            goal = e.tcp("left").copy()
            if rule == "left_pregrasp_aligned_insert":
                goal[:3, 3] = plate[:3, 3] - 0.055 * plate[:3, 1] + [0, 0, 0.031]
            elif rule == "left_plate_lifted_withdraw":
                from env.controller.simulator_core import fk
                from scipy.optimize import least_squares

                chain = e.chains["left"]
                joints = [e.dof(f"left_arm_joint{j}") for j in range(1, 8)]
                (lo, hi) = np.array([bounds for (_, axis, bounds) in chain if axis is not None]).T
                z0 = plate[2, 3]
                for waypoint in range(42):
                    plate = e.world(e.plate)
                    tip = e.tcp("left")
                    if plate[1, 3] < -0.095:
                        return
                    q = np.array([e.dc.get_dof_position(j) for j in joints])
                    q = np.clip(q, lo + 0.001, hi - 0.001)
                    mount = tip @ np.linalg.inv(fk(chain, q))
                    held = np.linalg.solve(tip, plate)
                    y0 = plate[1, 3]
                    y1 = max(-0.11, y0 - 0.021)
                    x1 = plate[0, 3] * 0.9
                    normal = plate[:3, 2].copy()
                    heading = plate[:3, 1].copy()

                    def loss(v):
                        p = mount @ fk(chain, v) @ held
                        (x, y, z) = p[:3, 3]
                        return np.r_[
                            0.95 * (x - x1),
                            2 * (y - y1),
                            1.2 * (z - z0),
                            0.22 * (p[:2, 2] - normal[:2]),
                            0.18 * (p[:2,1]-heading[:2]),
                            0.012 * (v - q),
                            0.001 * (v - (hi + lo) / 2),
                            5 * max(0.0, abs(x) - (0.13 if y > 0.04 else 0.21)),
                        ]

                    best = least_squares(loss, q, bounds=(np.maximum(lo+.0002,q-.20), np.minimum(hi-.0002,q+.20)), max_nfev=95)
                    goal = mount @ fk(chain, best.x)
                    if (goal @ held)[1, 3] > y0 - 0.004:
                        raise Miss("No reachable outward plate waypoint")
                    targets = {f"left_arm_joint{j}": float(v) for j, v in enumerate(best.x, 1)}
                    e.record(dict(op="joint_posture", targets=targets))
                    for u in np.linspace(0, 1, 20)[1:]:
                        for joint, value in zip(joints, q + (best.x-q)*u):
                            e.dc.set_dof_position_target(joint, float(value))
                        e.ticks(4)
                    e.ticks(20)
                    e._carry_check()
                    if not 0.99 < e.world(e.plate)[2, 3] < 1.26:
                        raise Miss("Plate outside withdrawal height")
                raise Miss("Plate did not clear the shelf")
            else:
                raise ValueError(rule)
            initial = e.tcp("left").copy()
            for t in np.linspace(0, 1, 1 + math.ceil(np.linalg.norm(goal[:3, 3] - initial[:3, 3]) / 0.025))[
                1:
            ]:
                nxt = initial.copy()
                nxt[:3, 3] += t * (goal[:3, 3] - initial[:3, 3])
                e.approach_door("left", nxt, tol=0.014 if rule == "left_plate_lifted_withdraw" else 0.005)

        e.base_rules.require = advance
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
        base_pose = e.link("base_link")
        initial = e.world(e.plate).copy()
        result.update(
            initial_plate_world=initial[:3, 3].tolist(),
            initial_plate_yaw_deg=float(np.degrees(np.arctan2(initial[1, 0], initial[0, 0]))),
            measured_station=[
                float(base_pose[0, 3]),
                float(base_pose[1, 3]),
                float(np.degrees(np.arctan2(base_pose[1, 0], base_pose[0, 0]))),
            ],
            initial_door_deg=e.angle("UpperDoor", "z"),
        )
        if (
            np.linalg.norm(
                np.array(result["measured_station"][:2]) - np.array(config["station_xy_m_yaw_deg"][:2])
            )
            > 0.001
            or abs(result["measured_station"][2] - 90) > 0.1
        ):
            raise Miss("Station mismatch")
        from shelf_guard import Guard

        e.shelf_guard = Guard(e)
        e.shelf_guard.capture()
        e.plate_poses = [initial.copy()]
        solid = e.stage.GetPrimAtPath(e.plate + "/Colliders/SolidInterior")
        result["solid_dynamic_plate"] = bool(solid and e.P.CollisionAPI(solid).GetCollisionEnabledAttr().Get()
            and not e.P.RigidBodyAPI(e.stage.GetPrimAtPath(e.plate)).GetKinematicEnabledAttr().Get())
        if not result["solid_dynamic_plate"]:
            raise Miss("Solid dynamic plate missing")
        if policy is not None:
            return policy(e)
        result.update(e.run_task())
        check = audit(e, case, result)
        if result["plate_penetrating_ticks"]:
            raise Miss("Gripper or arm entered the solid plate")
        if check["margin_violations"] or check["contact_ticks"] or check["shelf_transform_drift"] > 1e-06:
            raise Miss("Shelf clearance or fixation failed: " + str(check))
        if (
            not result["left_holds_plate"]
            or result["height_gain_m"] <= 0.035
            or result["plate_world_y_m"] >= -0.08
        ):
            raise Miss("Incomplete retrieval")
        result["final_plate_world"] = e.world(e.plate)[:3, 3].tolist()
        if not all((row["action"].get("hand", "left") == "left" for row in e.actions)):
            raise Miss("Unexpected hand")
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
                if hasattr(e,"plate_poses") and e.shelf_guard.frames and "plate_ticks_checked" not in result:
                    audit(e,case,result)
                finish(e, case, result)
        finally:
            e.close()
    return result
