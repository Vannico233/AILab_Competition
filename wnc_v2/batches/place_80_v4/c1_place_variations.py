"""Deterministic, stratified initial states and error parameters for C1 place."""

import json
from pathlib import Path
import random

from c1_110_stage import make_layer as compose_c1


GROUPS = (
    "station", "hold_pose", "grasp_offset", "fixture",
    "lateral", "yaw", "rim", "release",
)
GROUP_SIZE = 10
SEED_BASE = 261127400


def parameters(group, slot, reserve=0):
    """Randomize only the factor associated with this episode's review group."""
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
        # A reserve changes the draw but stays in the assigned stratum.
        fraction = (stratum(axis) + sampler.uniform(.15, .85)) / GROUP_SIZE
        return round(low + (high - low) * fraction, 6)

    def signed(limit, axis):
        return uniform(-limit, limit, axis)

    def side(axis):
        return -1 if stratum(axis) < GROUP_SIZE // 2 else 1

    changes = {}
    recovery = None

    if group == "station":
        changes = {
            "robot_world_x_m": signed(.075, 0),
            "robot_world_y_m": signed(.055, 1),
            "robot_world_yaw_deg": signed(3., 2),
        }
    elif group == "hold_pose":
        changes = {
            "tcp_delta_world_m": [signed(limit, i) for i, limit in enumerate((.024, .020, .028))],
            "tcp_delta_local_deg": [signed(limit, i + 3) for i, limit in enumerate((4., 5., 7.))],
        }
    elif group == "grasp_offset":
        # Pinching centers across the jaw axis. The pad can hold at a
        # deliberately different position along the plate's long side.
        longitudinal = side(3) * uniform(.0025, .0060, 2)
        changes = {
            "plate_delta_tcp_m": [signed(.0008, 0), 0., longitudinal],
            "plate_yaw_deg": signed(1.8, 1),
        }
    elif group == "fixture":
        changes = {
            "fixture_delta_world_m": [signed(.022, 0), signed(.018, 1)],
            "fixture_world_yaw_deg": signed(4., 2),
        }
    elif group == "lateral":
        recovery = {"offset_xy_m": [side(1) * uniform(.012, .027, 0), 0.]}
    elif group == "yaw":
        recovery = {"yaw_deg": side(1) * uniform(7., 18., 0)}
    elif group == "rim":
        recovery = {
            "offset_xy_m": [side(1) * uniform(.010, .018, 0), 0.],
            "clearance_m": uniform(.0004, .0010, 2),
        }
    elif group == "release":
        # The bare table region on the robot side clears both the nest and the
        # complete plate footprint. World +Y points from the nest toward R1.
        recovery = {
            "offset_xy_m": [signed(.020, 0), uniform(.150, .190, 1)],
            "release_height_m": uniform(.006, .012, 2),
        }

    plan = {
        "task": "place",
        "group": group,
        "slot": slot,
        "seed": seed,
        "changes": changes,
    }
    if recovery is not None:
        plan["recovery"] = {"kind": group, **recovery}
    if reserve:
        plan["reserve"] = reserve
    return plan


def make_layer(source, folder, plan, competition_scene):
    """Build a movable seed layer with the C1 room and calibrated place station."""
    from pxr import Gf, Sdf, Usd, UsdGeom
    from env import variations

    folder = Path(folder)
    changes = plan["changes"]
    station = {
        axis: changes.get(axis, 0.)
        for axis in ("robot_world_x_m", "robot_world_y_m")
    }
    # The C1 composer selects the table fixtures with the source task name.
    bridge_plan = {"task": "handoff", "changes": station}
    try:
        path = compose_c1(source, folder, bridge_plan, variations.make_layer, competition_scene)
    finally:
        (folder / "variation.json").write_text(
            json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )

    stage = Usd.Stage.Open(str(path))
    plate = stage.GetPrimAtPath("/World/SampleBox")
    plate.AddAppliedSchema("PhysxContactReportAPI")
    plate.CreateAttribute(
        "physxContactReport:threshold", Sdf.ValueTypeNames.Float, custom=False
    ).Set(0.)
    if plan["group"] == "station":
        robot = stage.GetPrimAtPath("/World/R1")
        orient = robot.GetAttribute("xformOp:orient")
        yaw = Gf.Rotation(Gf.Vec3d(0., 0., 1.), changes["robot_world_yaw_deg"]).GetQuat()
        orient.Set(yaw * orient.Get())
        base = stage.GetPrimAtPath("/World/R1/base_link")
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        pose = cache.GetLocalToWorldTransform(base)
        brake = stage.GetPrimAtPath("/World/StationBrake")
        brake.GetAttribute("physics:localPos0").Set(Gf.Vec3f(pose.ExtractTranslation()))
        rotation = pose.ExtractRotationQuat()
        brake.GetAttribute("physics:localRot0").Set(
            Gf.Quatf(rotation.GetReal(), Gf.Vec3f(rotation.GetImaginary()))
        )
    elif plan["group"] == "fixture":
        table = stage.GetPrimAtPath("/World/Table")
        nest = stage.GetPrimAtPath("/World/Table/Nest")
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        table_world = cache.GetLocalToWorldTransform(table)
        dx, dy = changes["fixture_delta_world_m"]
        local_delta = table_world.GetInverse().TransformDir(Gf.Vec3d(dx, dy, 0.))
        translate = nest.GetAttribute("xformOp:translate")
        translate.Set(translate.Get() + local_delta)
        UsdGeom.Xformable(nest).AddRotateZOp().Set(changes["fixture_world_yaw_deg"])

    if not stage.GetRootLayer().Save():
        raise OSError(f"Could not save place starting layer at {path}")
    return path

