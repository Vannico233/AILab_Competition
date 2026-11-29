"""Task 4 with a centered outside pinch and an exterior-grasp collision proxy."""
import math
import sys

import numpy as np

import held_plate_transfer as transfer_base
from supported_grasp import Expert as SupportedReset
from stable_level_transfer import StableTransfer

original_scene = transfer_base.start_scene
# Bounds of the 8 x 12 well array in plate coordinates, in metres.
CORE_LOW = np.array([-0.036, -0.054, 0.0016])
CORE_HIGH = np.array([0.036, 0.054, 0.042])


def exterior_scene(task, case):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    path = original_scene(task, case)
    stage = Usd.Stage.Open(str(path))
    cube = UsdGeom.Cube.Define(stage, "/World/SampleBox/Colliders/WellArrayGuard")
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*((CORE_LOW + CORE_HIGH) / 2)))
    cube.AddScaleOp().Set(Gf.Vec3d(*(CORE_HIGH - CORE_LOW)))
    cube.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    stage.GetRootLayer().Save()
    return path


def enters_wells(triangles):
    # Triangle/box separating axes, with a 0.5 mm numerical skin.
    center = (CORE_LOW + CORE_HIGH) / 2
    half = (CORE_HIGH - CORE_LOW) / 2 - 0.0005
    t = triangles - center
    t = t[((t.max(1) > -half) & (t.min(1) < half)).all(1)]
    if len(t) == 0:
        return False
    edges = np.roll(t, -1, axis=1) - t
    axes = [np.cross(edges[:, 0], edges[:, 1])]
    axes.extend(np.cross(edge, axis) for edge in edges.transpose(1, 0, 2) for axis in np.eye(3))
    candidates = np.ones(len(t), dtype=bool)
    for axis in axes:
        projection = np.einsum("nij,nj->ni", t, axis)
        radius = np.abs(axis) @ half
        keep = (projection.min(1) <= radius) & (projection.max(1) >= -radius)
        candidates &= keep
        if not candidates.any():
            return False
    return True


class OutsideTransfer(StableTransfer):
    reset_preload = 0.9
    fixed_support_until_pinch = True

    def reset_plate_pose(self):
        axes, center = super().reset_plate_pose()
        # Insert 30 mm deeper, so each open pad faces a different long side.
        return axes, center - 0.030 * axes[:, 1]

    def both(self, hand, part):
        if part != self.plate:
            return super().both(hand, part)
        sides = []
        for finger in ("l", "r"):
            link = f"/{self.actor}/{hand}_gripper_{finger}_finger_link/"
            sides.append(
                {
                    i
                    for i in (0, 1)
                    if any(
                        f"{part}/Colliders/Side{i}" in pair and any(link in p for p in pair)
                        for pair in self.contact
                    )
                }
            )
        return (0 in sides[0] and 1 in sides[1]) or (1 in sides[0] and 0 in sides[1])

    def finger_meshes(self):
        from pxr import Usd, UsdGeom

        meshes = []
        for hand in ("left", "right"):
            for finger in ("l", "r"):
                path = f"/World/R1/{hand}_gripper_{finger}_finger_link"
                root = self.stage.GetPrimAtPath(path)
                count = len(meshes)
                for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                    if "/visuals/" not in str(prim.GetPath()) or not prim.IsA(UsdGeom.Mesh):
                        continue
                    mesh = UsdGeom.Mesh(prim)
                    local = np.linalg.solve(self.world(path), self.world(str(prim.GetPath())))
                    points = np.asarray(mesh.GetPointsAttr().Get()) @ local[:3, :3].T + local[:3, 3]
                    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
                    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
                    start = np.r_[0, counts.cumsum()[:-1]]
                    faces = []
                    for j in range(2, max(counts)):
                        s = start[counts > j]
                        faces.extend(zip(indices[s], indices[s + j - 1], indices[s + j]))
                    meshes.append((path, points, np.asarray(faces)))
                if len(meshes) == count:
                    raise RuntimeError("Missing visual finger mesh: " + path)
        return meshes

    def check_fingers(self):
        plate = self.world(self.plate)
        for path, points, faces in self.meshes:
            tf = np.linalg.solve(plate, self.world(path))
            xyz = points @ tf[:3, :3].T + tf[:3, 3]
            if enters_wells(xyz[faces]):
                raise transfer_base.Miss(f"Finger entered well array: {path}, tick {self.tick}")

    def reset_grasp(self):
        self.receive_posture = {
            f"right_arm_joint{i}": math.radians(
                self.stage.GetPrimAtPath(f"/World/R1/joints/right_arm_joint{i}")
                .GetAttribute("drive:angular:physics:targetPosition")
                .Get()
            )
            for i in range(1, 8)
        }
        self.meshes = self.finger_meshes()
        self.prims = [p for p in self.stage.Traverse() if p.HasAPI(self.P.RigidBodyAPI)]
        self.start_tick = self.tick
        self.mark("Reset / center open left pads on opposite sidewalls")
        self.record_reset = True
        self.snapshot()
        try:
            SupportedReset.reset_grasp(self)
            self.check_fingers()
            self._carry_check()
        except Exception:
            self.active = True  # Save the actual reset attempt for failure replay.
            raise
        finally:
            self.record_reset = False
        self.frames.clear()
        self.labels.clear()
        self.times.clear()
        self.mark("Start / left pads holding opposite exterior walls")

    def ticks(self, n):
        if getattr(self, "record_reset", False):
            while n:
                step = min(n, 20 - (self.tick - self.start_tick) % 20)
                super().ticks(step)
                n -= step
                if (self.tick - self.start_tick) % 20 == 0:
                    self.snapshot()
                    self.check_fingers()
        elif self.active:
            while n:
                step = min(n, 6 - (self.tick - self.start_tick) % 6)
                super().ticks(step)
                n -= step
                if (self.tick - self.start_tick) % 6 == 0:
                    self.check_fingers()
        else:
            super().ticks(n)
