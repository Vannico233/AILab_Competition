"""Initialize the physical side pinch at a measured nonzero six-axis wrist pose."""

import numpy as np
from scipy.spatial.transform import Rotation


def track_open_wrist(e, target, miss, *, position_tolerance=.00018, angle_tolerance_deg=.065, held=False):
    """Use the measured articulated wrist to finish a small six-axis correction."""
    joints = [e.dof(f"left_arm_joint{i}") for i in range(1, 8)]
    limits = np.asarray([bounds for _, axis, bounds in e.chains["left"] if axis is not None])
    command = np.array([e.dc.get_dof_position(joint) for joint in joints])
    integral = np.zeros(6)
    settled = 0
    for _ in range(170):
        if held:
            e._carry_check()
            e.check_fingers()
        pose = e.tcp("left")
        delta = target[:3, 3] - pose[:3, 3]
        angular = Rotation.from_matrix(target[:3, :3] @ pose[:3, :3].T).as_rotvec()
        reached = np.max(abs(delta)) <= position_tolerance and np.max(abs(angular)) <= np.deg2rad(angle_tolerance_deg)
        settled = settled + 1 if reached else 0
        if settled >= 6:
            return pose
        links = [e.world(f"/World/{e.actor}/left_arm_link{i}") for i in range(1, 8)]
        axes = np.stack([link[:3, 2] / np.linalg.norm(link[:3, 2]) for link in links])
        origins = np.stack([link[:3, 3] for link in links])
        jacobian = np.vstack((np.cross(axes, pose[:3, 3] - origins).T, .22 * axes.T))
        error = np.r_[delta, .22 * angular]
        integral = np.clip(integral + .08 * error, -.0012, .0012)
        motion = np.clip(error + integral, -.0008, .0008)
        change = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + .00035 * np.eye(6), motion)
        actual = np.array([e.dc.get_dof_position(joint) for joint in joints])
        command = actual + np.clip(command - actual, -.022, .022) + .65 * np.clip(change, -.012, .012)
        command = np.clip(command, limits[:, 0] + 1e-4, limits[:, 1] - 1e-4)
        for joint, value in zip(joints, command):
            e.dc.set_dof_position_target(joint, float(value))
        e.ticks(4)
    raise miss(f"Measured wrist tracking stalled at {1e3*np.linalg.norm(delta):.3f} mm / "
               f"{np.degrees(np.linalg.norm(angular)):.3f} deg")


def perturb_open_wrist(e, plan, miss):
    changes = plan["changes"]
    nominal = e.tcp("left").copy()
    target = nominal.copy()
    target[:3, 3] += changes["tcp_delta_world_m"]
    target[:3, :3] = nominal[:3, :3] @ Rotation.from_euler("xyz", changes["tcp_delta_local_deg"], degrees=True).as_matrix()
    e.mark("Reset / track the sampled six-axis wrist pose with the left jaws open")
    pose = track_open_wrist(e, target, miss)
    e.side_place_hold_reference = (nominal, target)
    return pose @ np.linalg.inv(nominal)


def verify_loaded_pose(e, plan, initial, miss, measured_pose):
    """Check the sampled signs and per-axis amplitude after real side contact."""
    nominal, target = e.side_place_hold_reference
    actual = e.tcp("left")
    xyz = actual[:3, 3] - nominal[:3, 3]
    rpy = Rotation.from_matrix(nominal[:3, :3].T @ actual[:3, :3]).as_euler("xyz", degrees=True)
    changes = plan["changes"]
    position_ratio = xyz / np.asarray(changes["tcp_delta_world_m"])
    rotation_ratio = rpy / np.asarray(changes["tcp_delta_local_deg"])
    pos_error = float(np.linalg.norm(target[:3, 3] - actual[:3, 3]))
    rot_error = float(np.degrees(Rotation.from_matrix(target[:3, :3].T @ actual[:3, :3]).magnitude()))
    initial.update(left_tcp_nominal_world=measured_pose(nominal), left_tcp_world=measured_pose(actual),
                   left_tcp_target_world=measured_pose(target), left_tcp_actual_delta_world_m=xyz.tolist(),
                   left_tcp_actual_delta_local_rpy_deg=rpy.tolist(), left_tcp_target_error_m=pos_error,
                   left_tcp_target_error_deg=rot_error,
                   left_tcp_sample_agreement={"translation_by_axis": position_ratio.tolist(),
                                              "rotation_by_axis": rotation_ratio.tolist()})
    if (not np.all((.45 <= position_ratio) & (position_ratio <= 1.55)) or
            not np.all((.40 <= rotation_ratio) & (rotation_ratio <= 1.65)) or
            pos_error > .00065 or rot_error > .20 or not e.both("left", e.plate)):
        raise miss(f"Loaded 6D perturbation missed its sampled signs or amplitude: "
                   f"XYZ {position_ratio.round(3).tolist()}, RPY {rotation_ratio.round(3).tolist()}, "
                   f"{1e3*pos_error:.3f} mm / {rot_error:.3f} deg")
