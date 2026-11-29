"""Execute C1's six policy actions on an initialized Isaac episode.

Create one ActionInterface per episode after the head camera has been set up.
Pass the model's JSON reply to execute(). Its result has a terminated flag;
the status of a terminal action is the model's judgment of the outcome.

The head frame uses optical axes: +X right, +Y down, +Z forward. The hand
frames use the existing gripper TCP links: +X along approach, Y along pinch.
Pose fields x/y/z use metres and rx/ry/rz form a rotation vector in radians.
Head-frame poses are absolute. TCP-frame poses are relative to the TCP at
the start of the command. Gripper opening is a fraction of calibrated travel.
"""

import json
import math
from unittest.mock import patch

import numpy as np


POSE_FIELDS = ("x", "y", "z", "rx", "ry", "rz")
HANDS = ("left", "right")
FIELDS = {
    "move_eepose": {"op", "hand", "frame", "pose"},
    "set_gripper": {"op", "hand", "opening"},
    "done": {"op", "status"},
}
OPTICAL_TO_USD = np.diag([1.0, -1.0, -1.0, 1.0])
PADDLE = "/World/UpperDoor/Handle/Paddle"


def finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def unique_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Repeated field in action JSON")
    return value


def validate(action):
    """Check the exact six action variants before any simulator call."""
    if not isinstance(action, dict) or not isinstance(action.get("op"), str):
        raise ValueError("Expected one JSON action object")

    op = action["op"]
    if set(action) != FIELDS.get(op):
        raise ValueError(f"Unknown action or incorrect fields for {op!r}")

    if op == "done":
        if action["status"] not in ("success", "failure"):
            raise ValueError("done.status must be success or failure")
        return action

    hand = action["hand"]
    if hand not in HANDS:
        raise ValueError("hand must be left or right")

    if op == "move_eepose":
        if action["frame"] not in ("head_camera", f"{hand}_tcp"):
            raise ValueError(f"The {hand} hand accepts head_camera or {hand}_tcp")
        pose = action["pose"]
        if (not isinstance(pose, dict) or pose.keys() != set(POSE_FIELDS)
                or not all(finite_number(pose[key]) for key in POSE_FIELDS)):
            raise ValueError("pose requires six finite numbers: x, y, z, rx, ry, rz")
    else:
        opening = action["opening"]
        if not finite_number(opening) or not 0.0 <= opening <= 1.0:
            raise ValueError("opening must be a number in [0, 1]")

    return action


class ActionInterface:
    """Use the episode's live TCP state, IK controller and gripper drives."""

    def __init__(self, episode):
        self.episode = episode
        self.terminal_status = None
        self.shelf_guard = getattr(episode, "shelf_guard", None)
        if self.shelf_guard is None and getattr(episode, "task", None) in (1, "pick", "retrieve"):
            from env.controller.shelf_guard import Guard

            self.shelf_guard = Guard(episode)

    def execute(self, reply):
        """Accept a JSON reply or a decoded action and execute it once."""
        if self.terminal_status is not None:
            raise RuntimeError("Episode already terminated")
        action = validate(json.loads(reply, object_pairs_hook=unique_object) if isinstance(reply, str) else reply)
        if action["op"] == "done":
            self.terminal_status = action["status"]
            return {"terminated": True, "status": self.terminal_status}

        if self.shelf_guard is None:
            status = self._act(action)
        else:
            status = self._act_with_shelf_guard(action)
        return {"terminated": False, "status": status}

    def _act(self, action):
        hand = action["hand"]
        if action["op"] == "move_eepose":
            self._move_eepose(hand, action["frame"], action["pose"])
            return "target_reached"
        return self._set_gripper(hand, action["opening"])

    def _act_with_shelf_guard(self, action):
        e = self.episode
        guard = self.shelf_guard
        tick = e.ticks

        def require_clearance():
            cache = e.G.XformCache()
            shelf = np.asarray(cache.GetLocalToWorldTransform(guard.shelf)).T
            if np.max(abs(shelf - guard.initial)) > 1.e-6:
                raise RuntimeError("The refrigerator shelf moved during retrieval")
            matrices = np.stack([np.asarray(cache.GetLocalToWorldTransform(link)).T
                                 for link in guard.links])
            report = guard.audit(matrices[None], np.array([e.tick]), margin=0.001)
            if report["margin_violations"]:
                raise RuntimeError(f"Retrieval stopped at the shelf clearance limit on physics tick {e.tick}")

        def checked_ticks(count):
            for _ in range(count):
                tick(1)
                require_clearance()

        require_clearance()
        with patch.object(e, "ticks", checked_ticks):
            return self._act(action)

    def _move_eepose(self, hand, frame, pose):
        from scipy.spatial.transform import Rotation

        e = self.episode
        target = np.eye(4)
        target[:3, 3] = [pose[key] for key in POSE_FIELDS[:3]]
        target[:3, :3] = Rotation.from_rotvec([pose[key] for key in POSE_FIELDS[3:]]).as_matrix()

        if frame == "head_camera":
            camera_path = f"{e.index[e.actor, 'head_link2']}/SftCamera"
            if e.stage.GetPrimAtPath(camera_path).GetTypeName() != "Camera":
                raise RuntimeError(f"Missing head camera at {camera_path}")
            reference = e.world(camera_path) @ OPTICAL_TO_USD
        else:
            reference = e.tcp(hand)

        # Freeze the frame at action start. The existing servo takes a world TCP target.
        goal = reference @ target
        if not np.isfinite(goal).all():
            raise ValueError("Pose could not be resolved to a finite TCP target")
        e.approach_door(hand, goal, tol=0.008, rot_tol=0.12)

    def _set_gripper(self, hand, opening):
        e = self.episode
        name = f"{hand}_gripper_joint"
        joint = e.dof(name)
        prim = e.stage.GetPrimAtPath(f"/World/{e.actor}/joints/{name}")
        lower = prim.GetAttribute("physics:lowerLimit").Get()
        upper = prim.GetAttribute("physics:upperLimit").Get()
        if not finite_number(lower) or not finite_number(upper) or lower >= upper:
            raise RuntimeError(f"Missing calibrated gripper travel for {name}")

        # The composed C1 USD sets the open (lower) and closed (upper) limits.
        target = math.radians(upper + opening * (lower - upper))
        previous = e.dc.get_dof_position(joint)
        closing = target > previous
        e.dc.set_dof_position_target(joint, target)
        at_target = at_contact = 0

        for _ in range(600):
            e.ticks(1)
            angle = e.dc.get_dof_position(joint)
            settled = abs(angle - previous) < 0.001
            previous = angle
            reached = settled and abs(angle - target) <= 0.01
            at_target = at_target + 1 if reached else 0
            if at_target >= 18:
                return "target_reached"

            limited = (closing and not reached and settled
                       and any(e.both(hand, part) for part in (e.plate, PADDLE)))
            at_contact = at_contact + 1 if limited else 0
            if at_contact >= 18:
                return "contact_limited"

        raise RuntimeError(f"{hand} gripper did not settle at opening {opening}")
