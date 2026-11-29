"""Record one C1 side-pinch place with an exterior left-wrist camera and the fixed E view."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


HERE = Path(__file__).resolve().parent
C1 = HERE.parents[1]
SOURCE = C1 / "env/r1_runtime"
sys.path[:0] = [str(SOURCE), str(SOURCE / "experts/implementation"), str(SOURCE / "env/controller"),
               str(C1 / "batches"), str(C1 / "batches/left_place_80_v13"),
               str(C1 / "batches/place_80_v4")]

from c1_left_place_expert import LeftPlace
from c1_place_expert import BED, NEST, TOP, contact_pairs, gripper_contacts, holder_geometry, measured_pose, write_result


FPS = 24
STEP_TICKS = 120 // FPS
PLAYBACK_SPEED = 3
PINCH_TARGET_RAD = .7545
PINCH_LIMIT_RAD = .756
SIDE_CONTACT_REST_M = .00015
RAIL_CONTACT_REST_M = -.00018
MAX_VISUAL_OVERLAP_M = .00025
SIZE = (1920, 1440)
VIDEO_NAME = "c1_left_side_place.mp4"
AXIAL_PHASE = "Left / translate along the holder length at a constant height"
DESCENT_PHASE = "Left / lower vertically onto the holder while keeping the side grip"
ADJUST_PHASE = "Left / correct from the measured landing region toward the holder center"
# Camera poses in left TCP coordinates. +Y points to the outside of R1's left hand.
OUTER_VIEWS = (((-.085, .155, .145), 22.), ((-.088, .138, .104), 17.), ((-.115, .135, .120), 14.))
LOOK_IN_TCP = (.055, 0., -.013)


_MESH_EPS = 1e-9


def _triangulate(mesh):
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.intp)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.intp)
    starts = np.r_[0, counts.cumsum()[:-1]]
    faces = []
    for offset in range(2, int(counts.max())):
        start = starts[counts > offset]
        faces.append(np.column_stack((indices[start], indices[start + offset - 1], indices[start + offset])))
    return np.concatenate(faces)


def _hull(points):
    equations = np.unique(np.round(ConvexHull(points).equations, 11), axis=0)
    return equations[:, :3], equations[:, 3], points.min(axis=0), points.max(axis=0)


def _height_hulls(points):
    # Adjacent height rings are separate pieces. One convex hull for the whole
    # skirt would incorrectly carry its bottom flare up to the gripping band.
    height = np.round(points[:, 2], 7)
    levels, counts = np.unique(height, return_counts=True)
    if 2 <= len(levels) <= 12 and np.all(counts >= 3):
        return [_hull(points[(height == low) | (height == high)]) for low, high in zip(levels, levels[1:])]
    return [_hull(points)]


def build_mesh_guard(e):
    """Cache left finger/knuckle/palm meshes and actual plate height-band hulls."""
    from pxr import Usd, UsdGeom

    def visible_meshes(root):
        if not root:
            return []
        return [prim for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
                if prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible]

    def points_in(prim, root_from_world):
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        local = root_from_world @ e.world(str(prim.GetPath()))
        return mesh, points @ local[:3, :3].T + local[:3, 3]

    actor = getattr(e, "actor", "R1")
    links = [f"/World/{actor}/left_gripper_{side}_{piece}_link"
             for side in ("l", "r") for piece in ("finger", "knuckle", "inner_knuckle")]
    palm = f"/World/{actor}/left_arm_link7"
    roots = [(path, f"{path}/visuals") for path in links]
    roots.append((palm, f"{palm}/visuals/base_link"))
    gripper = []
    for link, root in roots:
        meshes = visible_meshes(e.stage.GetPrimAtPath(root))
        if not meshes:
            raise RuntimeError(f"Missing left gripper visual mesh: {root}")
        world_to_link = np.linalg.inv(e.world(link))
        for prim in meshes:
            mesh, points = points_in(prim, world_to_link)
            gripper.append((link, str(prim.GetPath()), points, _triangulate(mesh)))

    plate_hulls = []
    world_to_plate = np.linalg.inv(e.world(e.plate))
    for component in ("TransparentSkirt", "FootFlange"):
        path = f"{e.plate}/{component}"
        meshes = visible_meshes(e.stage.GetPrimAtPath(path))
        if not meshes:
            raise RuntimeError(f"Missing plate visual mesh: {path}")
        for prim in meshes:
            _, points = points_in(prim, world_to_plate)
            plate_hulls.extend(_height_hulls(points))
    return gripper, plate_hulls


def _clip_triangle(triangle, normals, offsets):
    polygon = triangle
    for normal, offset in zip(normals, offsets):
        signs = polygon @ normal + offset
        inside = signs <= _MESH_EPS
        if inside.all():
            continue
        if not inside.any():
            return None
        clipped = []
        for index, end in enumerate(polygon):
            previous = index - 1
            if inside[index] != inside[previous]:
                fraction = signs[previous] / (signs[previous] - signs[index])
                clipped.append(polygon[previous] + fraction * (end - polygon[previous]))
            if inside[index]:
                clipped.append(end)
        polygon = np.asarray(clipped)
    return polygon


def _exact_triangle_depth(triangle, normals, offsets):
    from scipy.optimize import linprog

    origin, edge_a, edge_b = triangle[0], triangle[1] - triangle[0], triangle[2] - triangle[0]
    constraints = np.column_stack((normals @ edge_a, normals @ edge_b, np.ones(len(normals))))
    result = linprog([0., 0., -1.], A_ub=np.vstack((constraints, [1., 1., 0.])),
                     b_ub=np.r_[-(normals @ origin + offsets), 1.], bounds=((0., 1.), (0., 1.), (0., None)),
                     method="highs")
    if not result.success:
        raise RuntimeError(f"Could not verify a candidate visible triangle overlap: {result.message}")
    return float(result.x[2])


def _mesh_hull_depth(points, faces, hull):
    normals, offsets, low, high = hull
    gap = float(np.max(np.maximum(points.min(axis=0) - high, low - points.max(axis=0))))
    if gap > _MESH_EPS:
        return -gap

    signed = points @ normals.T + offsets
    peak = -float(signed.max(axis=1).min())
    plane_min = signed[faces].min(axis=1)
    upper = -plane_min.max(axis=1)
    if peak < 0.:
        misses = upper[upper < 0.]
        if len(misses):
            peak = max(peak, float(misses.max()))
    candidates = np.flatnonzero(upper > max(peak, 0.) + _MESH_EPS)
    for index in candidates[np.argsort(upper[candidates])[::-1]]:
        if upper[index] <= peak + _MESH_EPS:
            break
        polygon = _clip_triangle(points[faces[index]], normals, offsets)
        if polygon is None:
            continue
        depths = -(polygon @ normals.T + offsets)
        center = float(depths.mean(axis=0).min())
        if center > _MESH_EPS:
            bound = float(depths.max(axis=0).min())
            if center <= MAX_VISUAL_OVERLAP_M < bound:
                bound = _exact_triangle_depth(points[faces[index]], normals, offsets)
            peak = max(peak, bound)
        elif center >= -_MESH_EPS:
            peak = max(peak, 0.)
    return peak


def mesh_clearance_m(e, guard):
    """Return a signed depth bound and the responsible gripper mesh prim path."""
    gripper, plate_hulls = guard
    world_to_plate = np.linalg.inv(e.world(e.plate))
    depth = -float("inf")
    responsible = ""
    for link, path, samples, faces in gripper:
        matrix = world_to_plate @ e.world(link)
        points = samples @ matrix[:3, :3].T + matrix[:3, 3]
        value = max(_mesh_hull_depth(points, faces, hull) for hull in plate_hulls)
        if value > depth:
            depth, responsible = value, path
    return depth, responsible


def calibrate_side_pinch(scene):
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.Open(str(scene))
    jaw = UsdPhysics.RevoluteJoint.Get(stage, "/World/R1/joints/left_gripper_joint")
    jaw.CreateUpperLimitAttr(math.degrees(PINCH_LIMIT_RAD))
    drive = UsdPhysics.DriveAPI.Get(jaw.GetPrim(), "angular")
    drive.CreateStiffnessAttr(12.)
    material = UsdShade.Material.Define(stage, "/World/PlacePhysics/SideGripMaterial")
    friction = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    friction.CreateStaticFrictionAttr(1.30)
    friction.CreateDynamicFrictionAttr(1.)
    material.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
    material.GetPrim().CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token,
                                        custom=False).Set("max")
    for name in ("Side0", "Side1"):
        side = stage.GetPrimAtPath(f"/World/SampleBox/Colliders/{name}")
        if not side.HasAPI(UsdPhysics.CollisionAPI):
            raise RuntimeError(f"Missing collision side {side.GetPath()}")
        side.AddAppliedSchema("PhysxCollisionAPI")
        side.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float, custom=False).Set(.002)
        side.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float, custom=False).Set(SIDE_CONTACT_REST_M)
        UsdShade.MaterialBindingAPI.Apply(side).Bind(material, materialPurpose="physics")
    fixture = stage.GetPrimAtPath(NEST)
    flange = UsdGeom.Mesh.Get(stage, "/World/SampleBox/FootFlange")
    foot_mesh = UsdGeom.Mesh.Define(stage, "/World/SampleBox/Colliders/Foot")
    UsdGeom.Xformable(foot_mesh).SetXformOpOrder([])
    foot_mesh.CreatePointsAttr(flange.GetPointsAttr().Get())
    foot_mesh.CreateFaceVertexIndicesAttr(flange.GetFaceVertexIndicesAttr().Get())
    foot_mesh.CreateFaceVertexCountsAttr(flange.GetFaceVertexCountsAttr().Get())
    foot_mesh.CreateExtentAttr(flange.GetExtentAttr().Get())
    foot_mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    foot = foot_mesh.GetPrim()
    UsdPhysics.MeshCollisionAPI.Apply(foot).CreateApproximationAttr("convexHull")
    for part in [foot, *(p for p in Usd.PrimRange(fixture) if p.HasAPI(UsdPhysics.CollisionAPI))]:
        part.AddAppliedSchema("PhysxCollisionAPI")
        part.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float, custom=False).Set(.002)
    rail_material = UsdShade.Material.Define(stage, "/World/PlacePhysics/SlidingGuideMaterial")
    rail_surface = UsdPhysics.MaterialAPI.Apply(rail_material.GetPrim())
    rail_surface.CreateStaticFrictionAttr(.25)
    rail_surface.CreateDynamicFrictionAttr(.16)
    rail_material.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
    rail_material.GetPrim().CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token,
                                             custom=False).Set("min")
    for end in ("End0", "End1"):
        rail = stage.GetPrimAtPath(f"{NEST}/Seat/{end}")
        rail.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float, custom=False).Set(RAIL_CONTACT_REST_M)
        UsdShade.MaterialBindingAPI.Apply(rail).Bind(rail_material, materialPurpose="physics")
    if not stage.GetRootLayer().Save():
        raise RuntimeError("Could not save calibrated rigid side contacts")


def define_outer_cameras(e):
    mount = e.index["R1", "left_wrist_camera_link"]
    mount_from_tcp = np.linalg.solve(e.world(mount), e.tcp("left"))
    cameras = []
    for index, (eye, focal_length) in enumerate(OUTER_VIEWS, 1):
        key = f"ExteriorPlaceCamera{index}"
        path = f"{mount}/{key}"
        optical = np.asarray(e.gf.Matrix4d().SetLookAt(
            e.gf.Vec3d(*eye), e.gf.Vec3d(*LOOK_IN_TCP), e.gf.Vec3d(0., 0., 1.)
        ).GetInverse()).T
        camera = e.G.Camera.Define(e.stage, path)
        camera.AddTransformOp().Set(e.gf.Matrix4d((mount_from_tcp @ optical).T.tolist()))
        camera.CreateHorizontalApertureAttr(36.)
        camera.CreateVerticalApertureAttr(27.)
        camera.CreateFocalLengthAttr(focal_length)
        camera.CreateClippingRangeAttr((.012, 35.))
        cameras.append(path)
    return cameras


class TimedCapture:
    def __init__(self, e, miss=RuntimeError):
        self.e = e
        self.miss = miss
        self.origin = e.tick
        self.prims = tuple(e.prims)
        self.frames = []
        self.labels = []
        self.ticks = []
        self.original = e.ticks
        self.sample()

    def sample(self):
        self.e.check_fingers()
        cache = self.e.G.XformCache()
        self.frames.append(np.stack([
            np.asarray(cache.GetLocalToWorldTransform(prim)).T for prim in self.prims
        ]).astype("float32"))
        self.labels.append(self.e.phase)
        self.ticks.append(self.e.tick - self.origin)

    def advance(self, n):
        while n:
            elapsed = self.e.tick - self.origin
            count = min(n, STEP_TICKS - elapsed % STEP_TICKS)
            self.original(count)
            n -= count
            if (self.e.tick - self.origin) % STEP_TICKS == 0:
                if self.e.carry and not self.e.both("left", self.e.plate):
                    raise self.miss("Continuous recording detected a break in the left side pinch")
                self.sample()


class SidePlace(LeftPlace):
    def before_descent(self, seat, rotation, along, side):
        return seat.copy()

    def after_landing(self, seat, rotation, along, side, plate):
        return plate

    def gripper_angle(self):
        e = self.e
        return float(e.dc.get_dof_position(e.dof("left_gripper_joint")))

    def robot_fixture_contacts(self):
        return contact_pairs(self.e, "/World/R1", "/World/Table")

    def foot_support(self, plate, bed_height):
        support = contact_pairs(self.e, self.e.plate + "/Colliders/Foot", BED)
        corners = np.array([[x, y, 0., 1.] for a in (-1., 1.) for b in (-1., 1.)
                            for x, y in ((a * .0395, b * .0629), (a * .0419, b * .0605))])
        z = corners @ plate[2]
        if not support or abs(plate[2, 3] - bed_height) > .0011 or np.ptp(z) > .0015:
            return []
        if abs(z.min() - bed_height) > .0007:
            return []
        return support

    def guide(self, center, rotation, *, touching=False, surface=False, vertical_reference=None):
        """Use measured plate feedback to land or move a few millimetres along the bed."""
        e = self.e
        tcp_goal = self.transform(center, rotation) @ np.linalg.solve(e.world(e.plate), e.tcp("left"))
        if vertical_reference is not None:
            reference_tcp, reference_plate_z = vertical_reference
            tcp_goal = reference_tcp.copy()
            tcp_goal[2, 3] += center[2] - reference_plate_z
        local = np.linalg.solve(e.link("base_link"), tcp_goal)
        e.record({"op": "move_tcp", "hand": "left", "xyz": local[:3, 3].round(5).tolist(),
                  "quat_xyzw": Rotation.from_matrix(local[:3, :3]).as_quat().round(5).tolist()})
        current = np.array([e.dc.get_dof_position(joint) for joint in self.joints])
        command = getattr(self, "last_guide_target", current)
        integral = np.zeros(6)
        steady = 0
        missing_support_ticks = 0
        plate_target = rotation.as_matrix()
        target = plate_target if vertical_reference is None else tcp_goal[:3, :3]
        near_rim = center[2] < self.bed_height + .031
        near_rails = vertical_reference is not None and center[2] < self.bed_height + .0065
        for iteration in range(250):
            e._carry_check()
            plate = e.world(e.plate)
            support = self.foot_support(plate, self.bed_height)
            if support and vertical_reference is not None and not surface:
                current = np.array([e.dc.get_dof_position(joint) for joint in self.joints])
                for joint, angle in zip(self.joints, current):
                    e.dc.set_dof_position_target(joint, float(angle))
                self.last_guide_target = current
                return True
            body = plate if vertical_reference is None else e.tcp("left")
            position = center - plate[:3, 3]
            if vertical_reference is not None:
                position = tcp_goal[:3, 3] - body[:3, 3]
                if self.plan["group"] == "hold_pose" and near_rails and iteration >= 20 and not support:
                    # A changed initial grip can yield slightly on the rails after the wrist reaches its height.
                    # Meter at most 0.85 mm of extra descent from the measured plate lag.
                    lag = max(0., plate[2, 3] - center[2] - .00030)
                    bias = min(.00085, .65 * lag)
                    position[2] -= bias
                    self.result["max_hold_descent_bias_m"] = max(bias, self.result.get("max_hold_descent_bias_m", 0.))
            attitude = target
            if near_rails and not support:
                projection = contact_pairs(e, e.plate + "/Colliders/Foot", NEST + "/Seat")
                if projection:
                    # Allow only a submillimetre trim once the bevel meets a guide rail.
                    shift = float(np.clip(.75 * (center[0] - plate[0, 3]), -.00078, .00078))
                    plate_turn = Rotation.from_matrix(plate_target @ plate[:3, :3].T).as_rotvec()
                    tilt = np.r_[np.clip(.65 * plate_turn[:2], -.012, .012), 0.]
                    attitude = Rotation.from_rotvec(tilt).as_matrix() @ target
                    position[0] += shift
                    self.result["max_rail_trim_m"] = max(abs(shift), self.result.get("max_rail_trim_m", 0.))
            turn = Rotation.from_matrix(attitude @ body[:3, :3].T).as_rotvec()
            if surface:
                missing_support_ticks = missing_support_ticks + 4 if not support else 0
                if missing_support_ticks > 24:
                    self.result["support_lost_pose"] = measured_pose(plate)
                    raise self.Miss("The plate lost bed support during the supported correction")
            x_tolerance, yaw_tolerance = .00045, .006
            if near_rim:
                x_tolerance, yaw_tolerance = .00016, .00145
            if vertical_reference is None and abs(center[2] - self.bed_height - .012) < 1e-7:
                x_tolerance, yaw_tolerance = .00008, .00070
            if vertical_reference is not None:
                x_tolerance, yaw_tolerance = .00025, .0025
            if support:
                x_tolerance, yaw_tolerance = .00028, .003
            aligned = (abs(position[0]) < x_tolerance and abs(position[1]) < .0005
                       and abs(turn[2]) < yaw_tolerance and max(abs(turn[:2])) < .006)
            height_ready = abs(position[2]) < .00075 and abs(center[2] - plate[2, 3]) < .0011
            reached = aligned and (bool(support) if touching or surface else height_ready)
            steady = steady + 1 if reached else 0
            if steady >= 5:
                self.last_guide_target = command.copy()
                return False
            links = [e.world(f"/World/R1/left_arm_link{i}") for i in range(1, 8)]
            axes = np.stack([link[:3, 2] / np.linalg.norm(link[:3, 2]) for link in links])
            origins = np.stack([link[:3, 3] for link in links])
            jac = np.vstack((np.cross(axes, body[:3, 3] - origins).T, .22 * axes.T))
            if support and (surface or touching):
                position[2] = np.clip(position[2], -.0003, .0003)
                integral[2] = 0.
            gap = np.r_[position, .22 * turn]
            integral_limit = .00055 if near_rim else .006
            integral = np.clip(integral + .075 * gap, -integral_limit, integral_limit)
            ceiling = .00070 if near_rim else .009
            motion = np.clip(gap + integral, -ceiling, ceiling)
            change = jac.T @ np.linalg.solve(jac @ jac.T + .00035 * np.eye(6), motion)
            current = np.array([e.dc.get_dof_position(joint) for joint in self.joints])
            lead_limit = .026 if near_rim else .045
            joint_step = .010 if near_rim else .023
            command = current + np.clip(command - current, -lead_limit, lead_limit) + .65 * np.clip(change, -joint_step, joint_step)
            command = np.clip(command, self.limits[:, 0] + 1e-4, self.limits[:, 1] - 1e-4)
            for joint, value in zip(self.joints, command):
                e.dc.set_dof_position_target(joint, float(value))
            try:
                e.ticks(4)
            except self.Miss:
                self.result["guide_stop"] = {"target_m": center.tolist(), "plate_world": measured_pose(e.world(e.plate)),
                                             "plate_in_tcp": measured_pose(np.linalg.solve(e.tcp("left"), e.world(e.plate))),
                                             "loaded_gripper_rad": self.gripper_angle(), "arm_rad": current.tolist(),
                                             "fixture_contacts": contact_pairs(e, e.plate, NEST),
                                             "tabletop_contacts": contact_pairs(e, e.plate, TOP),
                                             "robot_fixture_contacts": self.robot_fixture_contacts(),
                                             "grasp_contacts": gripper_contacts(e, "left")}
                raise
        self.result["guide_stop"] = {"target_m": center.tolist(), "plate_world": measured_pose(e.world(e.plate)),
                                     "loaded_gripper_rad": self.gripper_angle(), "arm_rad": current.tolist(),
                                     "angle_error_rad": turn.tolist(), "fixture_contacts": contact_pairs(e, e.plate, NEST),
                                     "robot_fixture_contacts": self.robot_fixture_contacts()}
        raise self.Miss(f"Left plate controller stalled: pose error {position.round(5).tolist()}, bed contacts {len(support)}")

    def seed_approach(self, target, orientation, reference):
        """Carry the side-held plate along a nearby IK branch with joint margin."""
        from scipy.optimize import least_squares

        e = self.e
        e._carry_check()
        current = np.array([e.dc.get_dof_position(joint) for joint in self.joints])
        chain = e.chains["left"]
        shoulder = e.link("left_arm_base_link")
        tcp = e.tcp("left")
        tool = np.linalg.solve(shoulder @ self.fk(chain, current), tcp)
        plate = e.world(e.plate)
        goal = self.transform(target, orientation) @ np.linalg.solve(plate, tcp)
        local = np.linalg.solve(shoulder, goal)
        rotation = Rotation.from_matrix(local[:3, :3])
        low = self.limits[:, 0] + .045
        high = self.limits[:, 1] - .045

        def residual(joints):
            predicted = self.fk(chain, joints) @ tool
            translation = predicted[:3, 3] - local[:3, 3]
            turn = (rotation.inv() * Rotation.from_matrix(predicted[:3, :3])).as_rotvec()
            return np.r_[translation, .25 * turn, .008 * (joints - reference), .005 * (joints - current)]

        fit = least_squares(residual, np.clip(current, low + .0001, high - .0001),
                            bounds=(low, high), max_nfev=95)
        translation_error = float(np.linalg.norm(fit.fun[:3]))
        rotation_error = float(np.linalg.norm(fit.fun[3:6]) / .25)
        if translation_error > .0025 or rotation_error > .035:
            raise self.Miss(f"Bounded left approach missed its target by "
                            f"{translation_error:.4f} m / {math.degrees(rotation_error):.2f} deg")
        e.approach_door("left", goal, seed=fit.x, tol=.013, rot_tol=.080)
        e._carry_check()

    def direct_place(self):
        e = self.e
        seat, rotation = holder_geometry(e)
        self.bed_height = seat[2]
        actual = Rotation.from_matrix(e.world(e.plate)[:3, :3])
        alternate = Rotation.from_euler("z", 180., degrees=True) * rotation
        if (actual.inv() * alternate).magnitude() < (actual.inv() * rotation).magnitude():
            rotation = alternate
        along = rotation.as_matrix()[:, 1].copy()
        if along @ (e.link("base_link")[:3, 3] - seat) < 0:
            along *= -1.
        side = np.cross(along, [0., 0., 1.])
        landing = seat.copy()

        q_start = np.array([e.dc.get_dof_position(joint) for joint in self.joints])
        q_far = np.array([.86773, -1.49240, .85848, -1.41347, .00436, -.27261, -1.39639])
        e.ticks(52)
        hover = landing + [0., 0., .114]
        staged = seat + .080 * along + [0., 0., .114]
        steps = (("Left / align with the holder centerline before entering", staged), (AXIAL_PHASE, hover))
        for step, (label, target) in enumerate(steps):
            e.mark(label)
            p = e.world(e.plate)[:3, 3].copy()
            start_rotation = Rotation.from_matrix(e.world(e.plate)[:3, :3])
            turn = (rotation * start_rotation.inv()).as_rotvec()
            count = int(max(1, math.ceil(np.linalg.norm(target - p) / .016)))
            for factor in np.linspace(0., 1., count + 1)[1:]:
                waypoint = p + factor * (target - p)
                try:
                    reference = q_start + factor * (q_far - q_start) if step == 0 else q_far
                    heading = Rotation.from_rotvec(turn * min(1., 1.8 * factor)) * start_rotation
                    self.seed_approach(waypoint, heading, reference)
                except self.Miss:
                    self.result["last_approach"] = {"plate_target_m": waypoint.tolist(),
                                                    "actual_plate": measured_pose(e.world(e.plate))}
                    raise
            self.last_guide_target = np.array([e.dc.get_dof_position(joint) for joint in self.joints])
            self.guide(target, rotation)
            xy = e.world(e.plate)[:2, 3] - seat[:2]
            self.result.setdefault("approach_centers_m", []).append(
                {"lateral": float(xy @ side[:2]), "longitudinal": float(xy @ along[:2]),
                 "height": float(e.world(e.plate)[2, 3])})

        landing = self.before_descent(seat, rotation, along, side)
        e.mark(DESCENT_PHASE)
        checkpoints = self.result["descent_checkpoints"] = []
        heights = (.092, .075, .057, .050, .042, .035, .030, .027, .024, .021, .018, .016, .014,
                   .012, .010, .009, .008, .007, .006, .005, .004, .00355, .00310, .00265, .00220,
                   .00175, .00130, .00085)
        vertical_reference = None
        supported = False
        for height in heights:
            supported = self.guide(landing + [0., 0., height], rotation, vertical_reference=vertical_reference)
            plate = e.world(e.plate)
            if height == .012:
                vertical_reference = (e.tcp("left").copy(), float(plate[2, 3]))
                self.last_guide_target = np.array([e.dc.get_dof_position(joint) for joint in self.joints])
            if height == .008:
                e.place_touch_preload = PINCH_TARGET_RAD
            if height == .005:
                e.place_touch_preload = min(e.place_touch_preload, .7523)
                e.dc.set_dof_position_target(e.dof("left_gripper_joint"), e.place_touch_preload)
            checkpoints.append({"height_m": height, "pose": measured_pose(plate),
                                "plate_in_tcp": measured_pose(np.linalg.solve(e.tcp("left"), plate))})
            if supported:
                break
        if not supported:
            self.guide(landing - [0., 0., .00045], rotation, touching=True, vertical_reference=vertical_reference)
        e.ticks(24)
        before = e.world(e.plate).copy()
        support = self.foot_support(before, seat[2])
        longitudinal = float((before[:3, 3] - seat) @ along)
        lateral = float((before[:3, 3] - seat) @ side)
        if not support or not e.both("left", e.plate) or max(abs(longitudinal), abs(lateral)) > .004:
            raise self.Miss(f"The measured landing was unstable or outside the holder center: {longitudinal:.4f} m")
        region = "center" if abs(longitudinal) <= .0006 else "near" if longitudinal > 0 else "far"
        self.result["first_landing"] = {"region": region,
                                        "longitudinal_m": longitudinal, "lateral_m": lateral,
                                        "pose_world": measured_pose(before), "bed_contacts": support,
                                        "side_grasp": gripper_contacts(e, "left")}

        before = self.after_landing(seat, rotation, along, side, before)
        longitudinal = float((before[:3, 3] - seat) @ along)
        lateral = float((before[:3, 3] - seat) @ side)
        needs_adjustment = math.hypot(longitudinal, lateral) > .0006
        if needs_adjustment:
            e.mark(ADJUST_PHASE)
            corrected_target = seat - [0., 0., .00032]
            self.guide(corrected_target, rotation, surface=True)
            e.ticks(12)
        after = e.world(e.plate).copy()
        correction = float((after[:3, 3] - before[:3, 3]) @ along)
        residual = float((after[:3, 3] - seat) @ along)
        remaining_error = float(np.linalg.norm(after[:2, 3] - seat[:2]))
        if remaining_error > .001:
            raise self.Miss(f"The supported plate did not settle near center: {remaining_error:.4f} m")
        self.result["supported_adjustment"] = {"needed": needs_adjustment, "displacement_m": correction,
                                                "remaining_offset_m": residual,
                                                "still_side_gripped": bool(e.both("left", e.plate)),
                                                "bed_contacts": self.foot_support(after, seat[2])}
        if not self.result["supported_adjustment"]["bed_contacts"]:
            raise self.Miss("The last measured adjustment pose was not supported by the bed")

        e.mark("Left / release the verified supported plate and withdraw along the side-grasp direction")
        e.carry = False
        e.grip("left", False)
        tip = e.tcp("left").copy()
        pull = tip[:3, 0].copy()
        pull[2] = 0.
        pull /= np.linalg.norm(pull)
        for length in (.030, .075, .121):
            goal = tip.copy()
            goal[:3, 3] -= length * pull
            e.approach_door("left", goal, tol=.0085, rot_tol=.083)
        e.ticks(85)
        closed = e.world(e.plate).copy()
        e.ticks(65)
        settled = e.world(e.plate)
        error = float(np.linalg.norm(settled[:2, 3] - seat[:2]))
        drift = float(np.linalg.norm(settled[:3, 3] - closed[:3, 3]))
        if (error > .002 or abs(settled[2, 3] - seat[2]) > .0015 or drift > .001
                or not contact_pairs(e, e.plate, BED) or gripper_contacts(e, "left")):
            raise self.Miss(f"Final bed support check failed: XY {error:.4f} m, drift {drift:.4f} m")
        self.check_fixed_camera()
        self.result.update(xy_error_m=error, final_drift_m=drift, final_pose_world=measured_pose(settled),
                           right_wrist_max_shift_m=self.max_camera_shift, right_wrist_max_turn_deg=self.max_camera_turn)
        e.record({"op": "done"})
        e.mark("Passed / plate supported and centered on the holder after wrist withdrawal")


def ffmpeg():
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    from imageio_ffmpeg import get_ffmpeg_exe
    return get_ffmpeg_exe()


def render(e, capture, left_cameras, right, work, output, result, *, replay=None):
    from pxr import Sdf, Usd, UsdGeom, UsdUtils
    from env.env import ENV
    from c1_place_lighting import apply_capture_profile

    if replay is None:
        paths = [p.GetPath() for p in capture.prims]
        replay = work / "side_place_replay.usdc"
        authored = Usd.Stage.Open(UsdUtils.FlattenLayerStack(e.stage))
        for path in paths:
            prim = authored.GetPrimAtPath(path)
            e.P.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
            xform = UsdGeom.Xformable(prim)
            xform.MakeMatrixXform()
            xform.SetResetXformStack(True)
        if not authored.GetRootLayer().Export(str(replay)):
            raise RuntimeError("Could not save the physical camera replay stage")
        np.savez_compressed(work / "timed_motion.npz", frames=capture.frames,
                            paths=[str(p) for p in paths], ticks=capture.ticks, phases=capture.labels)
        e.timeline.stop()
        e.app.update()
    else:
        paths = [Sdf.Path(path) for path in capture.paths]
    if not e.ctx.open_stage(str(replay)):
        raise RuntimeError("Could not open the physical camera replay")
    for _ in range(10):
        e.app.update()
    e.stage = stage = e.ctx.get_stage()
    if left_cameras is None:
        left_cameras = sorted(str(prim.GetPath()) for prim in stage.Traverse()
                              if prim.GetName().startswith("ExteriorPlaceCamera"))
    stage.GetSessionLayer().subLayerPaths.insert(0, str(ENV / "sim/full_light_setup.usda"))
    e.app.update()
    apply_capture_profile("place")
    layer = stage.GetRootLayer()
    attrs = [layer.GetAttributeAtPath(path.AppendProperty("xformOp:transform")) for path in paths]

    def position(index):
        with Sdf.ChangeBlock():
            for attr, matrix in zip(attrs, capture.frames[index]):
                attr.default = e.gf.Matrix4d(np.asarray(matrix).T.tolist())

    def product(camera, dimensions):
        sensor = e.rep.create.render_product(camera, dimensions)
        rgb = e.rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach([sensor.path])
        return sensor, rgb

    def close(pair):
        sensor, rgb = pair
        rgb.detach([sensor.path])
        sensor.destroy()

    def pixels(pair, dimensions):
        rgba = np.asarray(pair[1].get_data())
        if rgba.shape[:2] != dimensions[::-1] or rgba.ndim != 3 or rgba.shape[2] < 3:
            raise RuntimeError(f"Camera did not return {dimensions}: {rgba.shape}")
        return rgba[:, :, :3]

    def exposure(frame):
        sample = frame[::9, ::9, :].astype("float32")
        luma = sample @ np.array([.2126, .7152, .0722], dtype="float32")
        return float(luma.mean()), float(luma.std())

    def read_snapshot(sensors, dimensions, light, contrast, subframes):
        frames = None
        for attempt in range(4):
            e.rep.orchestrator.step(delta_time=0, rt_subframes=subframes if not attempt else 4,
                                    pause_timeline=True)
            try:
                frames = [pixels(sensor, dimensions) for sensor in sensors]
            except RuntimeError:
                continue
            if all(mean >= light and spread >= contrast for mean, spread in map(exposure, frames)):
                return frames
        if frames is None:
            raise RuntimeError(f"The renderer did not return a {dimensions} camera frame")
        return frames

    frame_ids = sorted({0, len(capture.frames) - 1, *[len(capture.frames)*n//10 for n in range(1, 10)]})
    choices = []
    corners = np.array([[x, y, z, 1.] for x in (-.044, .044) for y in (-.064, .064) for z in (.0, .043)])
    for rank, camera in enumerate(left_cameras):
        probe = product(camera, (640, 480))
        levels = []
        centers = []
        focal = UsdGeom.Camera.Get(stage, camera).GetFocalLengthAttr().Get()
        try:
            for i in frame_ids:
                position(i)
                (frame,) = read_snapshot([probe], (640, 480), 17., 3., 4)
                levels.append(exposure(frame))
                camera_world = e.world(camera)
                points = np.linalg.solve(camera_world, e.world(e.plate) @ corners.T).T
                centers.append(float(np.max(np.abs(points[:, :2] * [focal/18, focal/13.5] /
                                                   np.maximum(.001, -points[:, 2:3])))))
        finally:
            close(probe)
        mean_min = min(value[0] for value in levels)
        contrast_min = min(value[1] for value in levels)
        print("EXTERIOR_VIEW", camera, round(mean_min, 1), round(contrast_min, 1),
              round(max(centers), 3), flush=True)
        if mean_min >= 17. and contrast_min >= 3. and max(centers) < .98:
            choices.append((rank, max(centers), camera))
    if not choices:
        raise RuntimeError("No exterior left-wrist view kept the plate in frame and avoided dark frames")
    _, _, left = min(choices)
    result["left_wrist_camera"] = left
    result["right_wrist_camera"] = right
    pair = [product(camera, SIZE) for camera in (left, right)]
    temporary = output / "side_place.pending.mp4"
    binary = ffmpeg()
    args = [binary, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{SIZE[0] * 2}x{SIZE[1]}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
            "-preset", "fast", "-crf", "15", "-threads", "5", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(temporary)]
    stream = subprocess.Popen(args, stdin=subprocess.PIPE)
    min_light = [255., 255.]
    min_contrast = [255., 255.]
    playback_frames = range(0, len(capture.frames), PLAYBACK_SPEED)
    try:
        for number, index in enumerate(playback_frames):
            position(index)
            frames = read_snapshot(pair, SIZE, 15., 2.5, 6 if index == 0 else 4)
            for channel, frame in enumerate(frames):
                luma, contrast = exposure(frame)
                min_light[channel] = min(min_light[channel], luma)
                min_contrast[channel] = min(min_contrast[channel], contrast)
                if luma < 15. or contrast < 2.5:
                    raise RuntimeError(f"Unexpected occlusion in {'left' if channel == 0 else 'right'} wrist frame {index}")
            stream.stdin.write(np.concatenate(frames, axis=1).tobytes())
            if number % 72 == 0:
                print("VIDEO_FRAME", number, len(playback_frames), flush=True)
        stream.stdin.close()
        if stream.wait():
            raise RuntimeError("Video encoder did not finish")
        subprocess.run([binary, "-v", "error", "-xerror", "-i", str(temporary), "-f", "null", "-"], check=True)
        temporary.replace(output / VIDEO_NAME)
    finally:
        if stream.poll() is None:
            stream.kill()
            stream.wait()
        for camera in pair:
            try:
                close(camera)
            except (RuntimeError, TypeError) as error:
                if "Invalid NodeObj object" not in str(error):
                    raise
                print("RENDER_PRODUCT_ALREADY_RELEASED", str(error), flush=True)
    result.update(camera_resolution=list(SIZE), video_resolution=[SIZE[0] * 2, SIZE[1]], fps=FPS,
                  playback_speed=PLAYBACK_SPEED, original_frames=len(capture.frames),
                  frames=len(playback_frames), seconds=len(playback_frames) / FPS,
                  min_mean_luma=min_light, min_contrast=min_contrast)


def package(output):
    chunks = []
    digest = hashlib.sha256()
    parts = output / "transfer"
    parts.mkdir(exist_ok=True)
    source = output / VIDEO_NAME
    with source.open("rb") as stream:
        for index, data in enumerate(iter(lambda: stream.read(6 * 1024 * 1024), b"")):
            name = f"part{index:04d}"
            (parts / name).write_bytes(data)
            digest.update(data)
            chunks.append([name, len(data), hashlib.sha256(data).hexdigest()])
    pending = output / "video_ready.pending"
    pending.write_text(json.dumps({"name": VIDEO_NAME, "size": source.stat().st_size,
                                   "sha256": digest.hexdigest(), "chunks": chunks}), encoding="utf8")
    pending.replace(output / "video_ready.json")
    print("VIDEO_READY", source.stat().st_size, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", type=Path, help="Existing single-trial work directory to render again")
    parser.add_argument("--physical-result", type=Path, help="Verified contact result for the existing trial")
    args = parser.parse_args()
    if bool(args.replay) != bool(args.physical_result):
        parser.error("--replay and --physical-result must be supplied together")
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "multi_gpu": False})
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    work = HERE / "work"
    work.mkdir(exist_ok=True)
    result = {"passed": False, "single_trajectory": True, "manipulator": "left", "right_view": "E"}
    try:
        if args.replay is not None:
            import omni.replicator.core as rep
            import omni.usd
            from pxr import Gf, UsdGeom

            recorded = json.loads(args.physical_result.read_text(encoding="utf8"))
            if recorded.get("physical_passed") is not True:
                raise RuntimeError("The saved motion did not pass its physical contact checks")
            result.update({key: value for key, value in recorded.items() if key not in ("reason", "trace")})
            with np.load(args.replay / "timed_motion.npz", allow_pickle=False) as npz:
                capture = SimpleNamespace(frames=npz["frames"], ticks=npz["ticks"], paths=npz["paths"].tolist())
            if len(capture.frames) != len(capture.ticks) or not np.all(np.diff(capture.ticks) == STEP_TICKS):
                raise RuntimeError("Saved motion does not contain consecutive 24 fps physics states")
            camera = SimpleNamespace(app=app, ctx=omni.usd.get_context(), gf=Gf, rep=rep, plate="/World/SampleBox")
            camera.world = lambda path: np.asarray(UsdGeom.Xformable(camera.stage.GetPrimAtPath(path))
                                                   .ComputeLocalToWorldTransform(0), dtype=float).T
            right = result.get("right_wrist_camera", "/World/R1/right_wrist_camera_link/SftCamera")
            render(camera, capture, None, right, work, output, result,
                   replay=args.replay / "side_place_replay.usdc")
            result["passed"] = True
            write_result(output, result)
            package(output)
            return 0

        from agent_loop.history import EpisodeHistory
        from c1_left_place_variations import make_layer, nominal_parameters
        from env.controller.simulator_core import Miss, fk, pose, transform
        from env.env import ENV, TASK_CONFIG
        from experts import handoff
        from outside_wall_transfer import OutsideTransfer

        plan = nominal_parameters()
        plan["changes"].update(robot_world_x_m=0., robot_world_y_m=0.)
        scene = make_layer(ENV / "sim/stations/handoff.usda", work, plan,
                           C1 / "AILAB_Competition_Assets/competition.usda")
        calibrate_side_pinch(scene)
        result["holder_rail_rest_offset_m"] = RAIL_CONTACT_REST_M

        def run(e):
            expert = SidePlace(e, plan, result, Miss, pose, transform, EpisodeHistory, fk)
            e.record = expert.record
            e.snapshot = expert.snapshot
            try:
                expert.start()
                result["initial_loaded_gripper_rad"] = expert.gripper_angle()
                cameras = define_outer_cameras(e)
                capture = TimedCapture(e)
                with patch.object(e, "ticks", new=capture.advance):
                    expert.direct_place()
            except Exception:
                result["stopped_phase"] = e.phase
                raise
            if np.diff(capture.ticks).tolist() != [STEP_TICKS] * (len(capture.ticks) - 1):
                raise RuntimeError("Video must use consecutive 24 fps physics states")
            plate_index = next(i for i, prim in enumerate(capture.prims) if str(prim.GetPath()) == e.plate)
            axial = np.array([frame[plate_index, :3, 3] for frame, label in zip(capture.frames, capture.labels)
                              if label == AXIAL_PHASE])
            seat, orientation = holder_geometry(e)
            coords = (axial - seat) @ orientation.as_matrix()
            longitudinal_travel = float(np.ptp(coords[:, 1]))
            lateral_error = float(np.max(np.abs(coords[:, 0])))
            height_drift = float(np.ptp(coords[:, 2]))
            result["axial_travel"] = {"longitudinal_m": longitudinal_travel, "max_lateral_error_m": lateral_error,
                                      "height_range_m": height_drift}
            if longitudinal_travel < .07 or lateral_error > .005 or height_drift > .005:
                raise Miss(f"Measured approach departed from the holder axis: {result['axial_travel']}")
            result["physical_passed"] = True
            result["video_phases"] = [
                {"time_s": round(index / (FPS * PLAYBACK_SPEED), 3), "phase": phase}
                for index, phase in enumerate(capture.labels)
                if not index or phase != capture.labels[index - 1]
            ]
            write_result(output, result)
            render(e, capture, cameras, expert.camera_path, work, output, result)

        original_reset_pose = OutsideTransfer.reset_plate_pose
        original_check_fingers = OutsideTransfer.check_fingers
        original_carry_check = OutsideTransfer._carry_check
        audit = result["visible_mesh_audit"] = {"samples": 0, "maximum_overlap_m": 0.,
                                                "tolerance_m": MAX_VISUAL_OVERLAP_M}

        def centered_reset(e):
            axes, center = original_reset_pose(e)
            tcp = e.tcp("left")
            return axes, center - .005 * tcp[:3, 0] + .000325 * tcp[:3, 1]

        def check_plate_shell(e):
            if not hasattr(e, "place_mesh_guard"):
                e.place_mesh_guard = build_mesh_guard(e)
            depth, path = mesh_clearance_m(e, e.place_mesh_guard)
            audit["samples"] += 1
            if depth > audit["maximum_overlap_m"]:
                audit.update(maximum_overlap_m=float(depth), mesh=path, tick=e.tick, phase=e.phase)
            if depth > MAX_VISUAL_OVERLAP_M:
                raise Miss(f"Visible plate overlap {1e3 * depth:.3f} mm: {path} at physics tick {e.tick}")
            if depth > .00016 and e.carry and getattr(e, "place_touch_preload", 0.) > .752:
                e.place_touch_preload = max(.752, e.place_touch_preload - .00045)
                e.dc.set_dof_position_target(e.dof("left_gripper_joint"), e.place_touch_preload)
                audit["minimum_contact_pinch_target_rad"] = e.place_touch_preload
            original_check_fingers(e)

        def checked_carry(e):
            try:
                original_carry_check(e)
            except Miss:
                guard = e.place_mesh_guard if hasattr(e, "place_mesh_guard") else build_mesh_guard(e)
                depth, link = mesh_clearance_m(e, guard)
                result["grip_stop"] = {
                    "phase": e.phase, "tick": e.tick, "max_visual_depth_m": depth, "mesh": link,
                    "jaw_rad": float(e.dc.get_dof_position(e.dof("left_gripper_joint"))),
                    "plate_in_tcp": measured_pose(np.linalg.solve(e.tcp("left"), e.world(e.plate))),
                    "gripper_contacts": gripper_contacts(e, "left"),
                }
                raise

        with (patch.object(OutsideTransfer, "reset_preload", new=PINCH_TARGET_RAD),
              patch.object(OutsideTransfer, "reset_plate_pose", new=centered_reset),
              patch.object(OutsideTransfer, "check_fingers", new=check_plate_shell),
              patch.object(OutsideTransfer, "_carry_check", new=checked_carry)):
            handoff.run(app, list(TASK_CONFIG).index("handoff"), work, policy=run)
        result["passed"] = True
        write_result(output, result)
        package(output)
        return 0
    except Exception as error:
        result.update(passed=False, reason=str(error), trace=traceback.format_exc())
        write_result(output, result)
        traceback.print_exc()
        return 1
    finally:
        app.close()


if __name__ == "__main__":
    sys.exit(main())
