"""Measured decision history shared by R1 training and inference."""

import json
import math
from collections import deque
from copy import deepcopy


from env.env import ROLLOUT

HISTORY_LENGTH = ROLLOUT["history_length"]
HANDS = ("left", "right")


def _vector(values, count):
    if len(values) != count or not all(math.isfinite(value) for value in values):
        raise ValueError(f"Expected {count} finite proprioceptive measurements")
    return [float(value) for value in values]


def _observation(raw):
    # Only these decision-time fields are produced on the real inference path.
    hands = {}
    for side in HANDS:
        hand = raw["proprio"][side]
        angle = float(hand["gripper_rad"])
        if not math.isfinite(angle):
            raise ValueError("Invalid gripper angle")
        hands[side] = {
            "xyz": _vector(hand["xyz"], 3),
            "quat_xyzw": _vector(hand["quat_xyzw"], 4),
            "gripper_rad": angle,
        }
    return {
        "task": raw["task"],
        "robot": raw["robot"],
        "wrist": raw["wrist"],
        "proprio": hands,
        "base_xy_yaw": _vector(raw["base_xy_yaw"], 3),
    }


def _rotation_distance(q1, q2):
    # Quaternion signs can flip between observations of the same orientation.
    norm = math.sqrt(sum(x * x for x in q1) * sum(x * x for x in q2))
    if norm < 1e-12:
        raise ValueError("Zero-length TCP quaternion")
    cosine = abs(sum(x * y for x, y in zip(q1, q2))) / norm
    return 2 * math.acos(min(1.0, cosine))


def _feedback(before, after):
    x0, y0, yaw0 = before["base_xy_yaw"]
    x1, y1, yaw1 = after["base_xy_yaw"]
    dx, dy = x1 - x0, y1 - y0
    c, s = math.cos(yaw0), math.sin(yaw0)
    yaw_change = math.atan2(math.sin(yaw1 - yaw0), math.cos(yaw1 - yaw0))
    out = {"base_local_delta_m_rad": [round(v, 4) for v in (c * dx + s * dy, -s * dx + c * dy, yaw_change)]}
    for side in HANDS:
        old, new = before["proprio"][side], after["proprio"][side]
        out[side] = {
            "tcp_delta_m": [round(b - a, 4) for a, b in zip(old["xyz"], new["xyz"])],
            "tcp_rotation_rad": round(_rotation_distance(old["quat_xyzw"], new["quat_xyzw"]), 4),
            "gripper_delta_rad": round(new["gripper_rad"] - old["gripper_rad"], 4),
            "gripper_rad": new["gripper_rad"],
        }
    return out


class EpisodeHistory:
    """Create one instance after each reset. Feed observations before choosing an action."""

    def __init__(self):
        self._previous = None
        self._entries = deque(maxlen=HISTORY_LENGTH)

    def observe(self, raw_context, previous_action=None):
        """Supply the last executed action once its next observation is available."""
        current = _observation(raw_context)
        if self._previous is None:
            if previous_action is not None:
                raise ValueError("The first observation must have no preceding action")
        else:
            if not previous_action or previous_action["op"] == "done":
                raise ValueError("Expected an executed non-terminal action in this episode")
            if any(current[key] != self._previous[key] for key in ("task", "robot")):
                raise ValueError("Create a fresh history after resetting the episode")
            self._entries.append(
                {
                    "action": deepcopy(previous_action),
                    "feedback": _feedback(self._previous, current),
                }
            )
        self._previous = current
        return deepcopy({**current, "history": list(self._entries)})
