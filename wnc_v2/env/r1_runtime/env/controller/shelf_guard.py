"""Fixed collision shelf and mesh-based offline checks against every recorded physics tick."""
from pathlib import Path
import itertools, json
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema

SHELF = "/World/Fridge/Shelf"
PREFIX = (
    "/World/R1/left_arm",
    "/World/R1/right_arm",
    "/World/R1/left_gripper",
    "/World/R1/right_gripper",
    "/World/R1/left_wrist",
    "/World/R1/right_wrist",
)
CORNERS = np.asarray(list(itertools.product((-1, 1), repeat=3)))


def enable_fixed_shelf(stage):
    p = stage.GetPrimAtPath(SHELF)
    assert p.IsA(UsdGeom.Cube)
    UsdPhysics.CollisionAPI.Apply(p).CreateCollisionEnabledAttr(True)
    rb = UsdPhysics.RigidBodyAPI.Apply(p)
    rb.CreateRigidBodyEnabledAttr(True)
    rb.CreateKinematicEnabledAttr(True)
    col = PhysxSchema.PhysxCollisionAPI.Apply(p)
    col.CreateContactOffsetAttr(0.002)
    col.CreateRestOffsetAttr(0.0)
    PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)
    scene = next(q for q in stage.Traverse() if q.IsA(UsdPhysics.Scene))
    PhysxSchema.PhysxSceneAPI.Apply(scene).CreateEnableCCDAttr(True)
    for link in stage.GetPrimAtPath("/World/R1").GetChildren():
        if str(link.GetPath()).startswith(PREFIX) and link.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(link).CreateEnableCCDAttr(True)
    stage.GetRootLayer().Save()


def mx(cache, p):
    return np.asarray(cache.GetLocalToWorldTransform(p)).T


def triangles(v, counts, indices):
    if np.all(counts == 3):
        return indices.reshape(-1, 3)
    out = []
    start = 0
    for n in counts:
        ids = indices[start : start + n]
        start += n
        for k in range(1, n - 1):
            out.append((ids[0], ids[k], ids[k + 1]))
    return np.asarray(out, dtype=np.int32)


def surface_hits_box(tris, lo, hi):
    # Triangle / AABB separating-axis test: box axes, triangle normal, and
    # cross-products of the three triangle edges with the three box axes.
    tris = tris[np.all(tris.min(1) <= hi, axis=1) & np.all(tris.max(1) >= lo, axis=1)]
    if not len(tris):
        return False
    q = tris - (lo + hi) * 0.5
    half = (hi - lo) * 0.5
    edges = np.roll(q, -1, axis=1) - q
    mask = np.ones(len(q), bool)
    for axis in [np.cross(edges[:, 0], edges[:, 1])] + [
        np.cross(edges[:, i], a) for i in range(3) for a in np.eye(3)
    ]:
        dist = np.einsum("tvi,ti->tv", q, axis)
        rad = abs(axis) @ half
        mask &= (dist.min(1) <= rad + 1e-11) & (dist.max(1) >= -rad - 1e-11)
        if not mask.any():
            return False
    return bool(mask.any())


class Guard:
    def __init__(self, e):
        self.env = e
        self.ticks = []
        self.frames = []
        self.contacts = []
        self.drift = 0.0
        sf = e.stage.GetPrimAtPath(SHELF)
        self.shelf = sf
        assert (
            UsdPhysics.RigidBodyAPI(sf).GetKinematicEnabledAttr().Get()
            and UsdPhysics.CollisionAPI(sf).GetCollisionEnabledAttr().Get()
        )
        cache = UsdGeom.XformCache()
        M = mx(cache, sf)
        self.initial = M.copy()
        self.center = M[:3, 3]
        self.scale = np.linalg.norm(M[:3, :3], axis=0)
        self.axes = M[:3, :3] / self.scale
        self.half = self.scale * UsdGeom.Cube(sf).GetSizeAttr().Get() / 2
        assert np.allclose(self.axes.T @ self.axes, np.eye(3), atol=1e-5)
        self.links = []
        self.geo = []
        self.mesh_count = 0
        self.coll_count = 0
        for link in e.stage.GetPrimAtPath("/World/R1").GetChildren():
            if not str(link.GetPath()).startswith(PREFIX) or not link.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            inverse = np.linalg.inv(mx(cache, link))
            group = []
            for prim in Usd.PrimRange(link, Usd.TraverseInstanceProxies()):
                if not prim.IsA(UsdGeom.Mesh):
                    continue
                mesh = UsdGeom.Mesh(prim)
                pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
                if not len(pts):
                    continue
                tr = inverse @ mx(cache, prim)
                v = pts @ tr[:3, :3].T + tr[:3, 3]
                faces = triangles(
                    v,
                    np.asarray(mesh.GetFaceVertexCountsAttr().Get()),
                    np.asarray(mesh.GetFaceVertexIndicesAttr().Get()),
                )
                low, high = v.min(0), v.max(0)
                group.append((str(prim.GetPath()), (high + low) * 0.5, (high - low) * 0.5, v, faces))
                self.mesh_count += 1
                self.coll_count += int(prim.HasAPI(UsdPhysics.CollisionAPI))
            if group:
                self.links.append(link)
                self.geo.append(group)
        assert self.coll_count > 0 and all(
            any(("/" + a) in str(l.GetPath()) for l in self.links)
            for a in ("left_arm", "right_arm", "left_gripper", "right_gripper")
        )
        self.bounds = [
            (np.stack([g[1] for g in group]), np.stack([g[2] for g in group])) for group in self.geo
        ]

    def capture(self):
        e = self.env
        c = UsdGeom.XformCache()
        self.drift = max(self.drift, float(np.max(abs(mx(c, self.shelf) - self.initial))))
        self.ticks.append(int(e.tick))
        self.frames.append(np.stack([mx(c, p) for p in self.links]))
        if any(
            any(SHELF == v for v in pair) and any(str(v).startswith(PREFIX) for v in pair)
            for pair in e.contact
        ):
            self.contacts.append(e.tick)

    def audit(self, frames, ticks, margin=0.001, box=None):
        axes, center, half_box = box if box is not None else (self.axes,self.center,self.half)
        limiting = np.inf
        nearest = None
        hits = []
        padded = []
        narrow = False
        for j, (group, (centers, half)) in enumerate(zip(self.geo, self.bounds)):
            A = np.einsum("ij,tjk->tik", axes.T, frames[:, j, :3, :3])
            T = (frames[:, j, :3, 3] - center) @ axes
            c = np.einsum("tij,mj->tmi", A, centers) + T[:, None, :]
            radius = np.einsum("tij,mj->tmi", abs(A), half)
            dist = np.linalg.norm(np.maximum(abs(c) - radius - half_box, 0.0), axis=2)
            idx, part = np.unravel_index(np.argmin(dist), dist.shape)
            if dist[idx, part] < limiting:
                limiting = float(dist[idx, part])
                nearest = (int(ticks[idx]), group[part][0])
            for t, k in np.argwhere(dist <= np.sqrt(3) * margin + 1.0e-9):
                name, _, _, v, faces = group[k]
                world = v @ A[t].T + T[t]
                # Vertex bounds are tighter than transformed link-local boxes.
                sep = np.maximum(np.maximum(world.min(0) - half_box, -half_box - world.max(0)), 0.0)
                if sep.max() > margin:
                    continue
                narrow = True
                tri = world[faces]
                if surface_hits_box(tri, -half_box - margin, half_box + margin):
                    padded.append((int(ticks[t]), name))
                    if surface_hits_box(tri, -half_box, half_box):
                        hits.append((int(ticks[t]), name))
        return dict(
            ticks_checked=len(ticks),
            mesh_count=self.mesh_count,
            collision_meshes=self.coll_count,
            min_clearance_lower_bound_mm=1000 * max(limiting, margin if not padded else 0.0),
            nearest_broadphase=nearest,
            intersecting_tick_count=len(set(t for t, _ in hits)),
            first_intersections=hits[:8],
            margin_violations=len(set(t for t, _ in padded)),
            narrow_phase_used=narrow,
        )

    def finish(self, case):
        frames = np.asarray(self.frames)
        ticks = np.asarray(self.ticks)
        assert np.all(np.diff(ticks) == 1)
        result = self.audit(frames, ticks)
        result.update(
            contact_ticks=len(self.contacts),
            shelf_transform_drift=self.drift,
            shelf_size_m=(2 * self.half).tolist(),
            shelf_center_m=self.center.tolist(),
            kinematic=True,
            shelf_collider="UsdGeom.Cube",
            physics_hz=120,
        )
        (case / "shelf_clearance.json").write_text(json.dumps(result, indent=2))
        self.frames.clear()
        return result
