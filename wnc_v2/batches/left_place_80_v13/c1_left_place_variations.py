"""Balanced resets and physically testable faults for the C1 left-arm Place task."""

import random

from c1_place_variations import GROUPS, GROUP_SIZE, make_layer


SEED_BASE = 261127700


def nominal_parameters():
    """Use the nominal station for an uncounted physical smoke test."""
    return {
        "task": "place",
        "group": "nominal",
        "slot": -1,
        "seed": SEED_BASE - 1,
        "manipulator": "left",
        "observer": "right_wrist_E",
        "changes": {},
    }


def parameters(group, slot, reserve=0):
    """Draw the designated factor once per stratum, even for replacement seeds."""
    if group == "nominal" and slot == -1 and reserve == 0:
        return nominal_parameters()
    if group not in GROUPS or not 0 <= slot < GROUP_SIZE or reserve < 0:
        raise ValueError((group, slot, reserve))
    group_index = GROUPS.index(group)
    seed = SEED_BASE + 1000 * group_index + slot + 10000 * reserve
    sampler = random.Random(seed)

    def stratum(axis):
        bins = list(range(GROUP_SIZE))
        random.Random(SEED_BASE + 20000 + 40 * group_index + axis).shuffle(bins)
        return bins[slot]

    def uniform(low, high, axis):
        fraction = (stratum(axis) + sampler.uniform(.15, .85)) / GROUP_SIZE
        return round(low + (high - low) * fraction, 6)

    def signed(limit, axis):
        return uniform(-limit, limit, axis)

    def magnitude(low, high, axis, direction):
        sign = -1 if stratum(direction) < GROUP_SIZE // 2 else 1
        return sign * uniform(low, high, axis)

    changes = {}
    recovery = {}
    if group == "station":
        changes = {
            "robot_world_x_m": signed(.032, 0),
            "robot_world_y_m": signed(.028, 1),
            "robot_world_yaw_deg": signed(1.8, 2),
        }
    elif group == "hold_pose":
        changes = {
            "tcp_delta_world_m": [signed(limit, axis) for axis, limit in enumerate((.012, .011, .012))],
            "tcp_delta_local_deg": [signed(limit, axis) for axis, limit in enumerate((2., 2.5, 3.), 3)],
        }
    elif group == "grasp_offset":
        # The horizontal left pinch can slide along its approach direction.
        # This is the plate's long axis with the opposite sign at nominal reset.
        changes = {"plate_delta_tcp_m": [magnitude(.0025, .005, 0, 1), 0., 0.]}
    elif group == "fixture":
        changes = {
            "fixture_delta_world_m": [signed(.014, 0), signed(.012, 1)],
            "fixture_world_yaw_deg": signed(2.4, 2),
        }
    elif group == "lateral":
        recovery = {"offset_xy_m": [magnitude(.012, .024, 0, 1), 0.]}
    elif group == "yaw":
        recovery = {"yaw_deg": magnitude(7., 14., 0, 1)}
    elif group == "rim":
        recovery = {"offset_xy_m": [magnitude(.011, .018, 0, 1), 0.],
                    "clearance_m": uniform(.0004, .0010, 2)}
    elif group == "release":
        # World +Y points from the nest to R1. The complete plate footprint
        # lies on bare tabletop near the robot-side edge throughout the range.
        recovery = {"offset_xy_m": [uniform(.10, .15, 0), uniform(.213, .246, 1)],
                    "release_height_m": uniform(.015, .025, 2)}

    plan = {
        "task": "place",
        "group": group,
        "slot": slot,
        "seed": seed,
        "manipulator": "left",
        "observer": "right_wrist_E",
        "changes": changes,
    }
    if recovery:
        plan["recovery"] = {"kind": group, **recovery}
    if reserve:
        plan["reserve"] = reserve
    return plan
