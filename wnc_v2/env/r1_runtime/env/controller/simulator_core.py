"""MEGALAB expert collection. All controller positions are metres, angles radians."""
import argparse
import json
import math
import os
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[1] / "sim"
SCENE = ROOT / "megalab.usdc"
ASSET = ROOT / "galbot/usd/galbot_one_golf.usda"
TASKS = ("open", "retrieve", "close", "handoff", "pickup", "unlatch", "load")
INSTRUCTIONS = (
    "Grasp the green handle and open the upper refrigerator door past 90 degrees.",
    "Take the deep-well plate from the upper shelf and withdraw it through the open door.",
    "Close the upper door while keeping the plate in the other gripper.",
    "Carry the plate to the handoff table, seat it in the holder, release it and retract.",
    "Grasp the plate from the table holder and lift it clear.",
    "Carry the plate to the MEGA inlet and press the transparent flap open with the free hand.",
    "Seat the plate on the air-track carriage, release it and retract from the inlet.",
)
HANDS = ("left", "right")
V = lambda *x: np.array(x, dtype=float)


def transform(xyz, rotation):
    m = np.eye(4)
    m[:3, :3] = rotation.as_matrix()
    m[:3, 3] = xyz
    return m


def read_vec(node, key):
    return np.fromstring(node.get(key, "0 0 0"), sep=" ")


def arm_chain(side):
    joints = ET.parse(ROOT / "galbot/urdf/galbot_one_golf.urdf").findall("joint")
    by_child = {j.find("child").get("link"): j for j in joints}
    name = side + "_gripper_tcp_link"
    chain = []
    while name != side + "_arm_base_link":
        j = by_child[name]
        origin = j.find("origin")
        origin = origin if origin is not None else ET.Element("origin")
        mov = j.get("type") == "revolute"
        axis = read_vec(j.find("axis"), "xyz") if mov else None
        limits = tuple(float(j.find("limit").get(k)) for k in ("lower", "upper")) if mov else ()
        chain.append(
            (transform(read_vec(origin, "xyz"), R.from_euler("xyz", read_vec(origin, "rpy"))), axis, limits)
        )
        name = j.find("parent").get("link")
    return list(reversed(chain))


def fk(chain, q):
    m = np.eye(4)
    i = 0
    for offset, axis, _ in chain:
        m = m @ offset
        if axis is not None:
            m = m @ transform([0, 0, 0], R.from_rotvec(axis * q[i]))
            i += 1
    return m


def pose(xyz, approach, jaw):
    x = np.array(approach, dtype=float)
    x /= np.linalg.norm(x)
    y = np.array(jaw, dtype=float)
    y -= x * np.dot(x, y)
    y /= np.linalg.norm(y)
    return transform(xyz, R.from_matrix(np.column_stack((x, y, np.cross(x, y)))))


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False), encoding="utf8")
    tmp.replace(path)


class Miss(RuntimeError):
    """An unsuccessful physical attempt."""


class Episode:
    def __init__(self, app, seed, scale, start, scene_path=None):
        import omni.usd, omni.physx, omni.timeline, carb.settings
        from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema, UsdUtils
        from isaacsim.core.utils.extensions import enable_extension
        import omni.replicator.core as rep

        self.G, self.gf, self.P, self.rep = UsdGeom, Gf, UsdPhysics, rep
        self.app = app
        self.ctx = omni.usd.get_context()
        # The refrigerator start already contains R1 upright at the measured standoff.
        fridge_ready = start == 0
        self.ctx.open_stage(str(scene_path or (ROOT / "fridge_ready.usda" if fridge_ready else SCENE)))
        for _ in range(5):
            app.update()
        self.stage = s = self.ctx.get_stage()
        s.SetEditTarget(s.GetSessionLayer())
        carb.settings.get_settings().set_bool("/physics/updateToUsd", True)
        self.phys = omni.physx.get_physx_interface()
        self.sim = omni.physx.get_physx_simulation_interface()
        self.timeline = omni.timeline.get_timeline_interface()
        enable_extension("omni.isaac.dynamic_control")
        from omni.isaac.dynamic_control import _dynamic_control

        self.dc = _dynamic_control.acquire_dynamic_control_interface()
        self.index, self.chains, self.renders = {}, {}, {}
        self.standing_hand = os.environ.get("MEGALAB_STANDING_HAND", "")
        if self.standing_hand not in ("", "left", "right"):
            raise ValueError("Unknown standing hand")
        self.door_hand = self.standing_hand or "left"
        self.stand_stats = {}
        self.tick, self.latched, self.task = 0, True, start
        self.recovery = scale > 1.5
        self.contact = set()
        self.actor = "R1" if start < 4 else "R2"
        self.folder = None
        self.rows = []
        self.start = start
        self.ik_rng = np.random.default_rng(73)
        self.rng = np.random.default_rng(seed)
        self.plate = "/World/SampleBox" if start < 4 else "/World/HandoffBox"
        other = "/World/HandoffBox" if start < 4 else "/World/SampleBox"
        s.GetPrimAtPath(other).SetActive(False)
        # Perturb the source on the shelf. A seated plate has very little lateral clearance.
        delta = self.rng.uniform(-1, 1, 2) * scale * (0.018 if start < 4 else 0.0004)
        pr = s.GetPrimAtPath(self.plate)
        atr = pr.GetAttribute("xformOp:translate")
        atr.Set(atr.Get() + Gf.Vec3d(float(delta[0]), float(delta[1]), 0))
        if scene_path is None and start in (1, 2, 3):
            s.GetPrimAtPath("/World/UpperDoor").GetAttribute("xformOp:orient").Set(
                Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), 96.0).GetQuat())
            )
        for actor, (x, y, yaw) in {"R1": (-0.26, -0.73, 60.0), "R2": (-0.08, -4.20, 90.0)}.items():
            p = "/World/" + actor
            robot = UsdGeom.Xform.Define(s, p)
            if scene_path is None and (actor != "R1" or not fridge_ready):
                robot.GetPrim().GetReferences().AddReference(str(ASSET))
                robot.GetPrim().GetAttribute("xformOp:translate").Set(
                    (
                        x + scale * self.rng.uniform(-0.025, 0.025),
                        y + scale * self.rng.uniform(-0.025, 0.025),
                        0.004,
                    )
                )
                robot.GetPrim().GetAttribute("xformOp:orient").Set(
                    Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw + scale * self.rng.uniform(-2, 2)).GetQuat()
                )
            for side in HANDS:
                self.chains[side] = arm_chain(side)
            from pxr import Usd

            for prim in Usd.PrimRange(robot.GetPrim()):
                name = prim.GetName()
                if name in ("head_link2", "base_link") or any(
                    name == h + suffix
                    for h in HANDS
                    for suffix in ("_arm_base_link", "_gripper_tcp_link", "_wrist_camera_link")
                ):
                    self.index.setdefault((actor, name), str(prim.GetPath()))
                if name.endswith(("_r_finger_link", "_l_finger_link")) and prim.HasAPI(
                    UsdPhysics.RigidBodyAPI
                ):
                    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0)
        self.idpath = __import__("pxr.PhysicsSchemaTools", fromlist=["intToSdfPath"]).intToSdfPath
        self.sub = self.sim.subscribe_contact_report_events(self.contacts)
        self.flapdrive = UsdPhysics.DriveAPI(s.GetPrimAtPath("/World/FlapHinge"), "angular")
        self.timeline.play()
        app.update()
        self.arts = {a: self.dc.get_articulation(self.index[a, "base_link"]) for a in ("R1", "R2")}
        if not all(self.arts.values()):
            raise RuntimeError("G1 articulation failed to load")
        self.ticks(15)
        # The vendor zero configuration is a lateral T pose. Use joint drives to
        # settle into a bent-elbow ready pose before the first observation.
        ready = {
            "left": (-0.5, 0.60, 0.50, -1.95, 1.80, -0.25, -1.25),
            "right": (-0.020, -1.606, -0.591, 2.568, -0.913, -0.195, 0.618),
        }
        active = self.actor
        for actor in self.arts:
            if scene_path is not None or (actor == "R1" and fridge_ready):
                continue
            self.actor = actor
            for hand, angles in ready.items():
                for i, value in enumerate(angles, 1):
                    self.dc.set_dof_position_target(self.dof(f"{hand}_arm_joint{i}"), value)
        self.actor = active
        self.ticks(420)
        self.calibrate_cameras()

    def contacts(self, headers, points):
        from omni.physx.bindings._physx import ContactEventType

        for h in headers:
            pair = tuple(sorted(str(self.idpath(i)) for i in (h.collider0, h.collider1)))
            if h.type == ContactEventType.CONTACT_LOST:
                self.contact.discard(pair)
            else:
                self.contact.add(pair)

    def both(self, hand, part):
        return all(
            any(
                any(f"/{self.actor}/{hand}_gripper_{finger}_finger_link/" in v for v in pair)
                and any(part in v for v in pair)
                for pair in self.contact
            )
            for finger in ("l", "r")
        )

    def ticks(self, n):
        for _ in range(n):
            self.sim.simulate(1 / 120, self.tick / 120)
            self.sim.fetch_results()
            self.phys.update_transformations(False, True, False)
            self.tick += 1
            if self.latched and self.angle("Flap", "y") < -1.0:
                self.flapdrive.GetTargetPositionAttr().Set(88.0)
                self.latched = False

    def world(self, path):
        m = self.G.Xformable(self.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)
        return np.array(m, dtype=float).T

    def link(self, name):
        return self.world(self.index[self.actor, name])

    def tcp(self, h):
        return self.link(h + "_gripper_tcp_link")

    def angle(self, name, axis):
        rot = R.from_matrix(self.world("/World/" + name)[:3, :3])
        return rot.as_rotvec()[{"y": 1, "z": 2}[axis]] * 180 / math.pi

    def dof(self, name):
        h = self.dc.find_articulation_dof(self.arts[self.actor], name)
        if not h:
            raise RuntimeError("Missing active joint " + name)
        return h

    def calibrate_cameras(self):
        # Mounts are rigid to the head/wrist. Aim once in link coordinates at reset.
        for actor in self.arts:
            for tag in ("head", "left", "right"):
                key = "head_link2" if tag == "head" else tag + "_wrist_camera_link"
                mount = self.index[actor, key]
                parent = self.world(mount)
                base = self.world(self.index[actor, "base_link"])
                if tag == "head":
                    eye = parent[:3, 3] + base[:3, :3] @ V(0.09, 0, 0.045)
                    look = eye + base[:3, :3] @ V(1, 0, -0.12)
                    up = base[:3, 2]
                else:
                    tcp = self.world(self.index[actor, tag + "_gripper_tcp_link"])
                    eye = parent[:3, 3]
                    look = tcp[:3, 3] + 0.12 * tcp[:3, 0]
                    up = tcp[:3, 2]
                gf = self.gf
                mat = np.asarray(
                    gf.Matrix4d().SetLookAt(gf.Vec3d(*eye), gf.Vec3d(*look), gf.Vec3d(*up)).GetInverse()
                ).T
                cam = self.G.Camera.Define(self.stage, mount + "/SftCamera")
                cam.AddTransformOp().Set(gf.Matrix4d((np.linalg.inv(parent) @ mat).T.tolist()))
                cam.CreateFocalLengthAttr(14.0)
                cam.CreateHorizontalApertureAttr(36.0)
                cam.CreateClippingRangeAttr((0.007, 25.0))

    def decision_context(self, hand):
        base = self.link("base_link")
        state = {}
        for side in HANDS:
            m = np.linalg.inv(base) @ self.tcp(side)
            state[side] = dict(
                xyz=m[:3, 3].round(4).tolist(),
                quat_xyzw=R.from_matrix(m[:3, :3]).as_quat().round(4).tolist(),
                gripper_rad=round(self.dc.get_dof_position(self.dof(side + "_gripper_joint")), 4),
            )
        return dict(
            task=INSTRUCTIONS[self.task],
            robot=self.actor,
            wrist=hand,
            proprio=state,
            base_xy_yaw=[*base[:2, 3].round(3), round(math.atan2(base[1, 0], base[0, 0]), 3)],
        )

    def record(self, act):
        if self.folder is None:
            return
        hand = (self.door_hand, "right", "left", "right", "right", "left", "right")[self.task]
        context = self.decision_context(hand)
        self.rows.append(dict(context=context, rgb=self.rgb(hand), action=act))

    def move(self, hand, goal, loose=False):
        base = self.link("base_link")
        g = np.linalg.inv(base) @ goal
        self.record(
            dict(
                op="move_tcp",
                hand=hand,
                xyz=g[:3, 3].round(5).tolist(),
                quat_xyzw=R.from_matrix(g[:3, :3]).as_quat().round(5).tolist(),
            )
        )
        chain = self.chains[hand]
        hs = [self.dof(f"{hand}_arm_joint{i}") for i in range(1, 8)]
        q = np.array([self.dc.get_dof_position(h) for h in hs])
        low, high = np.array([lim for _, a, lim in chain if a is not None]).T
        start = self.tcp(hand)
        # Interpolate the TCP path, including orientation, to avoid cutting through fixtures.
        r0, r1 = [R.from_matrix(m[:3, :3]) for m in (start, goal)]
        rv = (r1 * r0.inv()).as_rotvec()
        n = max(
            1,
            math.ceil(np.linalg.norm(start[:3, 3] - goal[:3, 3]) / 0.035),
            math.ceil(np.linalg.norm(rv) / 0.15),
        )
        for k in range(1, n + 1):
            f = k / n
            waypoint = transform((1 - f) * start[:3, 3] + f * goal[:3, 3], R.from_rotvec(f * rv) * r0)
            local = np.linalg.inv(self.link(hand + "_arm_base_link")) @ waypoint
            target_r = R.from_matrix(local[:3, :3])

            def residual(candidate):
                m = fk(chain, candidate)
                return np.r_[
                    m[:3, 3] - local[:3, 3],
                    0.25 * (R.from_matrix(m[:3, :3]) * target_r.inv()).as_rotvec(),
                    0.0005 * (candidate - q),
                ]

            best = least_squares(
                residual, np.clip(q, low + 1e-6, high - 1e-6), bounds=(low, high), max_nfev=60
            )
            if np.linalg.norm(best.fun[:6]) > 0.014:
                for attempt in range(8):
                    trial = least_squares(
                        residual, self.ik_rng.uniform(low, high), bounds=(low, high), max_nfev=70
                    )
                    if trial.cost < best.cost:
                        best = trial
                    if np.linalg.norm(best.fun[:6]) < 0.009:
                        break
            q = best.x
            for h, val in zip(hs, q):
                self.dc.set_dof_position_target(h, float(val))
            self.ticks(18)
        # A wrist branch change can take several simulated seconds at G1 speed.
        for _ in range(48):
            self.ticks(10)
            tcp = self.tcp(hand)
            pos_error = np.linalg.norm(tcp[:3, 3] - goal[:3, 3])
            angle_error = (R.from_matrix(tcp[:3, :3]) * r1.inv()).magnitude()
            if pos_error < 0.009 and angle_error < 0.10:
                break
        err = np.linalg.norm(self.tcp(hand)[:3, 3] - goal[:3, 3])
        print(
            "REACH",
            hand,
            "goal",
            goal[:3, 3].round(3),
            "actual",
            self.tcp(hand)[:3, 3].round(3),
            "orientation_deg",
            round(math.degrees(angle_error), 1),
            flush=True,
        )
        if err > (0.035 if loose else 0.025):
            raise Miss(f"{hand} TCP error {err:.3f} m")

    def grip(self, hand, close, part=None):
        self.record(dict(op="gripper", hand=hand, state="close" if close else "open"))
        joint = self.dof(hand + "_gripper_joint")
        target = 1.65 if close else 0.0
        self.dc.set_dof_position_target(joint, target)
        stable = 0
        for _ in range(600):
            self.ticks(1)
            reached = (
                self.both(hand, part)
                if close and part
                else abs(self.dc.get_dof_position(joint) - target) < 0.05
            )
            stable = stable + 1 if reached else 0
            if stable >= 18 and (close or _ >= 69):
                return
        raise Miss(
            f"{hand} gripper timeout on {part or 'free motion'}; joint={self.dc.get_dof_position(joint):.3f}"
        )

    def base_waypoint(self, goal):
        base = self.link("base_link")
        delta = base[:2, :2].T @ (np.asarray(goal[:2]) - base[:2, 3])
        yaw = math.atan2(base[1, 0], base[0, 0])
        self.record(
            dict(
                op="move_base",
                dx=round(float(delta[0]), 4),
                dy=round(float(delta[1]), 4),
                dyaw=round((goal[2] - yaw + math.pi) % (2 * math.pi) - math.pi, 4),
            )
        )
        self.drive_base(goal)

    def drive_base(self, goal):
        dc = self.dc
        body = dc.get_articulation_root_body(self.arts[self.actor])
        for _ in range(1400):
            m = self.link("base_link")
            delta = np.array(goal[:2]) - m[:2, 3]
            yaw = math.atan2(m[1, 0], m[0, 0])
            dyaw = (goal[2] - yaw + math.pi) % (2 * math.pi) - math.pi
            if np.linalg.norm(delta) < 0.012 and abs(dyaw) < 0.025:
                break
            vel = delta * min(1.8, 0.30 / max(1e-6, np.linalg.norm(delta)))
            dc.set_rigid_body_linear_velocity(body, (float(vel[0]), float(vel[1]), 0.0))
            dc.set_rigid_body_angular_velocity(body, (0.0, 0.0, float(np.clip(dyaw, -0.55, 0.55))))
            self.ticks(4)
        else:
            raise Miss("Dock timeout")
        dc.set_rigid_body_linear_velocity(body, (0.0, 0.0, 0.0))
        dc.set_rigid_body_angular_velocity(body, (0.0, 0.0, 0.0))
        self.ticks(20)

    def close(self):
        for prod, ann in self.renders.values():
            try:
                ann.detach([prod.path])
            except TypeError as exc:
                if "Invalid NodeObj" not in str(exc):
                    raise
                print("RGB detach:", str(exc), flush=True)
        for prod, _ in self.renders.values():
            prod.destroy()
        self.renders.clear()
        self.sub = None
        self.timeline.stop()
        self.app.update()
        self.ctx.close_stage()
        self.app.update()
