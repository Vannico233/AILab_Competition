"""Balanced physical probes for the C1 direct left-side placement expert."""

import random


GROUPS = ("station", "hold_pose", "grasp_offset", "fixture", "lateral", "yaw", "rim", "release")
SHOTS = 20
RESERVES = 24
SEED_BASE = 261127900


def parameters(group, slot, reserve=0):
    """Sample one slot, retaining its sign and stratum across retry seeds."""
    if group not in GROUPS or not 0 <= slot < SHOTS or not 0 <= reserve <= RESERVES:
        raise ValueError((group, slot, reserve))

    group_index = GROUPS.index(group)
    seed = SEED_BASE + group_index * 1_000 + slot + reserve * 10_000
    sampler = random.Random(seed)

    def sample(low, high, axis):
        # Give each sign the full magnitude range. Independent seeded permutations
        # assign those signed magnitude bands to slots for each sampled axis.
        bands = list(range(SHOTS))
        random.Random(SEED_BASE + 300_000 + group_index * 100 + axis).shuffle(bands)
        half = SHOTS // 2
        sign = -1 if bands[slot] < half else 1
        fraction = (bands[slot] % half + sampler.uniform(.15, .85)) / half
        return sign, round(low + (high - low) * fraction, 6)

    def signed(low, high, axis):
        sign, value = sample(low, high, axis)
        return sign * value

    changes = {}
    recovery = None
    if group == "station":
        changes = {
            "robot_world_x_m": signed(0., .003, 0),
            "robot_world_y_m": signed(0., .003, 1),
            "robot_world_yaw_deg": signed(0., .22, 2),
        }
    elif group == "hold_pose":
        changes = {
            "tcp_delta_world_m": [signed(.0007, .0025, axis) for axis in range(3)],
            "tcp_delta_local_deg": [signed(.20, .65, axis) for axis in range(3, 6)],
        }
    elif group == "grasp_offset":
        changes = {"plate_delta_tcp_m": [signed(.0016, .0032, 0), 0., 0.]}
    elif group == "fixture":
        changes = {
            "fixture_delta_world_m": [signed(0., .0025, axis) for axis in range(2)],
            "fixture_world_yaw_deg": signed(0., .25, 2),
        }
    elif group == "yaw":
        sign, magnitude = sample(2.5, 4., 0)
        recovery = {"kind": group, "sign": sign, "yaw_deg": magnitude}
    else:
        # A release fault starts on the Bed, ahead of placement confirmation.
        # Its offset is longitudinal and the same side grip is re-established there.
        limits = {"lateral": (.005, .008), "rim": (.0014, .0019), "release": (.0015, .0022)}
        sign, magnitude = sample(*limits[group], 0)
        recovery = {"kind": group, "sign": sign, "offset_m": magnitude}

    changes.setdefault("robot_world_x_m", 0.)
    changes.setdefault("robot_world_y_m", 0.)
    plan = {
        "task": "place",
        "group": group,
        "slot": slot,
        "seed": seed,
        "manipulator": "left",
        "observer": "right_wrist_E",
        "changes": changes,
    }
    if recovery is not None:
        plan["recovery"] = recovery
    if reserve:
        plan["reserve"] = reserve
    return plan
