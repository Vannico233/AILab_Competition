"""Compose the competition room with the calibrated R1 collection stations."""

from functools import partial
from pathlib import Path


COLLECTION_INTERFACE = (
    "/World/R1/base_link",
    "/World/R2/base_link",
    "/World/UpperDoor/Handle/Paddle",
    "/World/SampleBox",
    "/World/Table/Nest/Seat/Bed",
    "/World/Flap",
)


def make_layer(source, folder, plan, original, competition_scene):
    """Apply the frozen variation, then add the visual layer used in the c1 trial."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    scene_path = original(source, folder, plan)
    stage = Usd.Stage.Open(str(scene_path))
    root = stage.GetRootLayer()
    # Episodes are promoted out of their attempt directory and later copied.
    root.subLayerPaths[0] = Path(source).resolve(strict=True).as_posix()

    lab = UsdGeom.Xform.Define(stage, "/World/CompetitionLab")
    lab.GetPrim().GetReferences().AddReference(
        Path(competition_scene).resolve(strict=True).as_posix(), Sdf.Path("/World/Lab")
    )
    handoff = plan["task"] == "handoff"
    offset = (-1.91, -1.30, -0.003) if handoff else (-1.805, -0.784, -0.003)
    lab.AddTranslateOp().Set(Gf.Vec3d(*offset))

    # Each trial supplied its interaction fixtures from the measured station.
    # Remove the coincident visual props and keep the room as context.
    fixtures = lab.GetPath().AppendPath("Meshes/laboratory_0000")
    suppressed = ("mobile_table_0000", "locating_fixture_0000") if handoff else ("refrigerator_0000",)
    for name in (*suppressed, "well_plate_0000"):
        path = fixtures.AppendChild(name)
        prim = stage.GetPrimAtPath(path)
        if not prim:
            raise RuntimeError(f"Competition room is missing {path}")
        prim.SetActive(False)

    for prim in Usd.PrimRange(lab.GetPrim(), Usd.TraverseInstanceProxies()):
        collision = prim.HasAPI(UsdPhysics.CollisionAPI)
        rigid_body = prim.HasAPI(UsdPhysics.RigidBodyAPI)
        joint = prim.IsA(UsdPhysics.Joint)
        if (collision or rigid_body or joint) and prim.IsInstanceProxy():
            raise RuntimeError(f"Competition room has instanced physics at {prim.GetPath()}")
        if collision:
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False).Set(False)
        if rigid_body:
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False).Set(False)
        if joint:
            UsdPhysics.Joint(prim).CreateJointEnabledAttr(False).Set(False)
        if prim.IsA(UsdShade.Shader) and not prim.IsInstanceProxy():
            source_asset = prim.GetAttribute("info:mdl:sourceAsset")
            asset = source_asset.Get() if source_asset else None
            if asset and asset.path == "../Materials/OmniGlass.mdl":
                # The archive's glass module imports a dependency it does not
                # ship. Use the Isaac Sim MDL library's matching material.
                source_asset.Set(Sdf.AssetPath("OmniGlass.mdl"))

    legacy_hidden = ("Fridge", "UpperDoor") if handoff else ("Table",)
    for name in ("Room", "MEGA", "Carriage", "Flap", "FlapMount", *legacy_hidden):
        prim = stage.GetPrimAtPath("/World/" + name)
        if prim:
            UsdGeom.Imageable(prim).MakeInvisible()

    missing = [path for path in COLLECTION_INTERFACE if not stage.GetPrimAtPath(path)]
    if missing:
        raise RuntimeError(f"Collection station is missing {', '.join(missing)}")
    if not root.Save():
        raise OSError(f"Could not save {scene_path}")
    return scene_path


def configure(competition_scene):
    """Install the scene composer before running the frozen collector."""
    from env import variations

    scene = Path(competition_scene).resolve(strict=True)
    variations.make_layer = partial(make_layer, original=variations.make_layer, competition_scene=scene)
