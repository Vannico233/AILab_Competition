"""Reproducible station overrides. Slot 0..4 is the review pilot, within train."""
import json
import math
import os
import random


def parameters(task, slot, reserve=0):
    if not 0 <= slot < 110:
        raise ValueError("slot must be in 0..109")
    seed = 26112500 + 1000 * ("open", "retrieve", "close", "handoff").index(task) + slot
    if reserve < 0 or (slot < 5 and reserve):
        raise ValueError("Review seeds are fixed and reserve must be nonnegative")
    seed += 10000 * reserve
    rng = random.Random(seed)
    # Stratify the five review scenes across each range; later slots sample the same support.
    def draw(limit, stride=1, shift=0):
        u = (((slot * stride + shift) % 5 + rng.uniform(.15, .85)) / 5
             if slot < 5 else rng.random())
        return round((2 * u - 1) * limit, 6)

    if task == "open":
        changes = {"left_arm_joint3_deg": draw(2), "left_arm_joint5_deg": draw(2, 2, 2)}
    elif task == "retrieve":
        changes = {"plate_x_m": draw(.045), "plate_y_m": draw(.030, 2, 3),
                   "plate_yaw_deg": draw(12, 3, 1)}
    elif task == "close":
        changes = {"door_angle_deg": 96 + draw(2.5)}
    else:
        changes = {"robot_world_x_m": draw(.075), "robot_world_y_m": draw(.055, 2, 3)}
    return dict(task=task, slot=slot, seed=seed, split="train" if slot<100 else "validation" if slot<105 else "test",
                lighting="full_light", changes=changes, **({"reserve": reserve} if reserve else {}))


def make_layer(source, folder, plan):
    from pxr import Gf, Sdf, Usd, UsdGeom
    path = folder / "seeded_start.usda"
    stage = Usd.Stage.CreateNew(str(path))
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(source, folder).replace(os.sep, "/")]
    # USD reads the stage axis, units and default prim from the root layer.
    base = Sdf.Layer.FindOrOpen(str(source))
    for key in ("upAxis", "metersPerUnit", "defaultPrim", "timeCodesPerSecond", "framesPerSecond"):
        if base.pseudoRoot.HasInfo(key):
            stage.SetMetadata(key, base.pseudoRoot.GetInfo(key))
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1 and stage.GetDefaultPrim()
    task, delta = plan["task"], plan["changes"]
    def attr(prim, field):
        return stage.GetPrimAtPath(prim).GetAttribute(field)
    def shift(prim, field, x, y):
        a = attr(prim, field)
        v = a.Get()
        a.Set(type(v)(v[0]+x, v[1]+y, v[2]))
    def yaw(prim, degrees):
        half = math.radians(degrees) / 2
        attr(prim, "xformOp:orient").Set(Gf.Quatf(math.cos(half), 0., 0., math.sin(half)))
    if task == "open":
        for joint, degrees in delta.items():
            prim = "/World/R1/joints/" + joint.removesuffix("_deg")
            for field in ("drive:angular:physics:targetPosition", "state:angular:physics:position"):
                a = attr(prim, field)
                a.Set(a.Get()+degrees)
    elif task == "retrieve":
        shift("/World/SampleBox","xformOp:translate",delta["plate_x_m"],delta["plate_y_m"])
        yaw("/World/SampleBox",delta["plate_yaw_deg"])
    elif task == "close":
        yaw("/World/UpperDoor",delta["door_angle_deg"])
    else:
        dx, dy = delta["robot_world_x_m"], delta["robot_world_y_m"]
        shift("/World/R1","xformOp:translate",dx,dy)
        shift("/World/StationBrake","physics:localPos0",dx,dy)
    stage.GetRootLayer().Save()
    (folder / "variation.json").write_text(json.dumps(plan, indent=2))
    return path
