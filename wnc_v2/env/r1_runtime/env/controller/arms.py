"""Dispatch one policy command to the fixed-base Isaac articulation."""
import numpy as np
from scipy.spatial.transform import Rotation

from env.tool import validate


def execute(e, action):
    from door_control import DoorControl

    validate(action)
    op = action["op"]
    if op == "move_tcp":
        goal = np.eye(4)
        goal[:3, 3] = action["xyz"]
        goal[:3, :3] = Rotation.from_quat(action["quat_xyzw"]).as_matrix()
        DoorControl.approach_door(e, action["hand"], e.link("base_link") @ goal, tol=0.008, rot_tol=0.12)
    elif op == "joint_posture":
        targets = action["targets"]
        for name, angle in targets.items():
            prim = e.stage.GetPrimAtPath(f"/World/R1/joints/{name}")
            limits = np.radians(
                [prim.GetAttribute("physics:lowerLimit").Get(), prim.GetAttribute("physics:upperLimit").Get()]
            )
            if not limits[0] <= angle <= limits[1]:
                raise ValueError(f"{name} outside joint limits")
        e.posture(targets)
    elif op == "gripper":
        hand = action["hand"]
        closing = action["state"] == "close"
        joint = e.dof(hand + "_gripper_joint")
        target = 1.65 if closing else 0.0
        e.dc.set_dof_position_target(joint, target)
        stable = 0
        for tick in range(600):
            e.ticks(1)
            reached = abs(e.dc.get_dof_position(joint) - target) < 0.05
            if closing:
                reached |= any(e.both(hand, part) for part in (e.plate, "/World/UpperDoor/Handle/Paddle"))
            stable = stable + 1 if reached else 0
            if stable >= 18 and (closing or tick >= 69):
                return
        raise RuntimeError(f"{hand} gripper did not settle")
    else:
        raise ValueError("done terminates the trajectory in the agent loop")
