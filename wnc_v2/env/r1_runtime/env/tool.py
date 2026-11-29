"""The entire policy-facing action space. Targets use base_link and SI units."""
import json
import math
import re

FIELDS = {
    "move_tcp": {"op", "hand", "xyz", "quat_xyzw"},
    "gripper": {"op", "hand", "state"},
    "joint_posture": {"op", "targets"},
    "done": {"op"},
}


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate(action):
    if not isinstance(action, dict) or not isinstance(action.get("op"), str):
        raise ValueError("Expected one JSON action object")
    op = action["op"]
    if set(action) != FIELDS.get(op):
        raise ValueError(f"Unknown operation or incorrect fields: {action}")
    if "hand" in action and action["hand"] not in ("left", "right"):
        raise ValueError("Expected left or right hand")
    if op == "move_tcp":
        for key, size in (("xyz", 3), ("quat_xyzw", 4)):
            v = action[key]
            if not isinstance(v, list) or len(v) != size or not all(map(number, v)):
                raise ValueError(f"Invalid {key}")
        if abs(math.hypot(*action["quat_xyzw"]) - 1) > 0.002:
            raise ValueError("Expected a unit quaternion")
    if op == "gripper" and action["state"] not in ("open", "close"):
        raise ValueError("Expected open or close")
    if op == "joint_posture":
        targets = action["targets"]
        if (
            not isinstance(targets, dict)
            or not targets
            or not all(
                re.fullmatch(r"(left|right)_arm_joint[1-7]", key) and number(v) for key, v in targets.items()
            )
        ):
            raise ValueError("Expected named arm joints and finite angles in radians")
    return action


def decode(reply):
    return validate(json.loads(reply))
