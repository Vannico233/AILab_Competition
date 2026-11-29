"""Collect C1 left-side Place with verified disturbances and matched camera data."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import traceback
from unittest.mock import patch
from zipfile import BadZipFile, ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from c1_side_place_preview import (
    AXIAL_PHASE, BED, C1, MAX_VISUAL_OVERLAP_M, NEST, PINCH_TARGET_RAD, RAIL_CONTACT_REST_M,
    SOURCE, STEP_TICKS, SidePlace, TimedCapture, build_mesh_guard, calibrate_side_pinch,
    contact_pairs, define_outer_cameras, holder_geometry, measured_pose, mesh_clearance_m,
)
from c1_side_place_batch_rules import GROUPS, RESERVES, SHOTS, parameters
from c1_side_place_batch_media import export_media
from c1_side_place_hold_recovery import perturb_open_wrist, track_open_wrist, verify_loaded_pose
from c1_side_place_release_recovery import release_after_landing, validate_release
from c1_left_place_variations import make_layer
import c1_place_collect as storage


HERE = Path(__file__).resolve().parent
DATASET = C1 / "dataset/left_side_place_160"
LOCKS = C1 / "collection/left_side_place_160_locks"
NOMINAL_GRASP_X = .04610
INSTRUCTION = (
    "Use the left gripper to hold the deep-well plate by its exterior sides. Align with the holder "
    "centerline, move along the holder length at a constant height, lower vertically onto the holder, "
    "and release after confirming support. Recover any observed placement error with the left hand. "
    "The right wrist camera stays in its fixed observation pose."
)


class RimTouched(Exception):
    pass


class BatchPlace(SidePlace):
    def record(self, action):
        super().record(action)
        if self.recording:
            self.e.decisions[-1][1]["task"] = INSTRUCTION
            self.e.actions[-1]["context"]["task"] = INSTRUCTION

    def start(self):
        if self.plan["group"] == "hold_pose":
            # The physical robot has already moved to the sampled pose with its jaws open.
            # Retain the normal recorder initialization and skip the legacy loaded-arm anchor.
            self.refine_loaded_hold = True
            with patch.object(self, "plan", dict(self.plan, group="direct_hold_reset")):
                super().start()
            verify_loaded_pose(self.e, self.plan, self.result["initial"], self.Miss, measured_pose)
        else:
            super().start()
        if self.plan["group"] == "grasp_offset":
            requested = self.plan["changes"]["plate_delta_tcp_m"][0]
            actual = self.result["initial"]["plate_pose_left_tcp"]["xyz_m"][0] - NOMINAL_GRASP_X
            self.result["initial"]["measured_grasp_depth_delta_m"] = actual
            if not .35 <= actual / requested <= 2.0:
                raise self.Miss(f"Sampled side-pinch insertion was not realized: {actual:.5f} m")

    def stable_grasp(self, ticks, reference=None, translation=.0035):
        e = self.e
        if getattr(self, "refine_loaded_hold", False):
            self.refine_loaded_hold = False
            e.mark("Reset / compensate the sampled wrist pose after the plate takes load")
            _, target = e.side_place_hold_reference
            track_open_wrist(e, target, self.Miss, position_tolerance=.00013,
                             angle_tolerance_deg=.050, held=True)
        return super().stable_grasp(ticks, reference, translation)

    def rim_probe(self, shifted, rotation):
        e = self.e
        rail_paths = [f"{NEST}/Seat/End{i}" for i in range(2)]
        rail_tops = {}
        for path in rail_paths:
            rail = e.world(path)
            rail_tops[path] = float(rail[2, 3] + .5 * np.abs(rail[2, :3]).sum())
        rail_top = max(rail_tops.values())
        for height in (.030, .016, .010):
            self.guide(shifted + [0., 0., height], rotation)
        pre = e.world(e.plate).copy()
        reference = np.linalg.solve(e.tcp("left"), pre)
        original = e.ticks
        hit = {}
        foot_ring = np.array([[x, y, 0., 1.] for a in (-1., 1.) for b in (-1., 1.)
                              for x, y in ((a * .0395, b * .0629), (a * .0419, b * .0605))])

        def until_touch(n):
            for _ in range(n):
                original(1)
                plate = e.world(e.plate)
                lowest = float((foot_ring @ plate[2]).min())
                relative = np.linalg.solve(e.tcp("left"), plate)
                drift = float(np.linalg.norm(relative[:3, 3] - reference[:3, 3]))
                tilt = float(Rotation.from_matrix(rotation.as_matrix().T @ plate[:3, :3]).magnitude())
                if drift > .002 or tilt > .025 or not e.both("left", e.plate):
                    raise self.Miss("Rim probe moved the plate in the side pinch")
                for rail in rail_paths:
                    pairs = contact_pairs(e, e.plate + "/Colliders/Foot", rail)
                    gap = lowest - rail_tops[rail]
                    if pairs and -.00065 <= gap <= .00045 and not self.foot_support(plate, self.bed_height):
                        hit.update(rim_contacts=pairs, foot_to_rim_m=gap, grip_shift_m=drift)
                        raise RimTouched

        probe = shifted.copy()
        probe[2] = rail_top - .00035
        try:
            with patch.object(e, "ticks", new=until_touch):
                self.guide(probe, rotation, vertical_reference=(e.tcp("left").copy(), float(pre[2, 3])))
        except RimTouched:
            return hit
        raise self.Miss("No geometrically verified premature rim contact")

    def before_descent(self, seat, rotation, along, side):
        e = self.e
        disturbance = self.plan.get("recovery")
        if disturbance is None:
            return seat.copy()
        kind, direction = disturbance["kind"], disturbance["sign"]
        if kind == "release":
            return seat.copy()
        hover = seat + [0., 0., .065]
        e.mark("Left / prepare a clear hover before the recovery probe")
        self.guide(hover, rotation)
        self.fault_begin(kind, seat, rotation)
        shifted = seat.copy()
        heading = rotation
        if kind == "yaw":
            e.mark("Injected / approach with a yaw error")
            heading = Rotation.from_euler("z", direction * disturbance["yaw_deg"], degrees=True) * rotation
        else:
            e.mark("Injected / approach off the holder centerline")
            shifted += direction * disturbance["offset_m"] * side
        self.guide(shifted + [0., 0., .065], heading)
        plate = e.world(e.plate)
        evidence = {}
        if kind == "yaw":
            yaw = self.measured_fault(seat, rotation)["plate_rpy_from_target_deg"][-1]
            if yaw * direction < 1.8:
                raise self.Miss("Sampled yaw error did not occur physically")
            evidence["observed_yaw_deg"] = yaw
        else:
            offset = float((plate[:3, 3] - seat) @ side)
            if offset * direction < .65 * disturbance["offset_m"]:
                raise self.Miss("Sampled lateral error did not occur physically")
            evidence["observed_lateral_m"] = offset
        if kind == "rim":
            e.mark("Injected / touch the rim before centering")
            evidence.update(self.rim_probe(shifted, rotation))
        self.fault_observed(seat, rotation, **evidence)
        if kind == "rim":
            e.mark("Recovery / lift vertically clear of the contacted rim")
            lifted = e.tcp("left").copy()
            lifted[2, 3] += .026
            e.approach_door("left", lifted, tol=.0045, rot_tol=.050)
            if any(contact_pairs(e, e.plate, rail) for rail in (f"{NEST}/Seat/End0", f"{NEST}/Seat/End1")):
                raise self.Miss("Rim recovery did not lift clear")
            self.last_guide_target = np.array([e.dc.get_dof_position(joint) for joint in self.joints])
        e.mark("Recovery / restore the centered level pose over the holder")
        self.guide(hover, rotation)
        centered = self.measured_fault(seat, rotation)
        if (np.linalg.norm(centered["plate_offset_to_holder_m"][:2]) > .00085
                or abs(centered["plate_rpy_from_target_deg"][-1]) > .45):
            raise self.Miss("The recovery did not restore a centered level hover")
        self.result["recovery"]["corrected_hover"] = centered
        return seat.copy()

    def after_landing(self, seat, rotation, along, side, plate):
        if self.plan["group"] == "release":
            return release_after_landing(self, seat, rotation, along, side, plate)
        return plate


@contextmanager
def calibrated_handoff(plan, result, environment, miss):
    stock_reset = environment.reset_plate_pose
    stock_guard = environment.check_fingers
    audit = result["visible_mesh_audit"] = {"samples": 0, "maximum_overlap_m": 0.,
                                           "tolerance_m": MAX_VISUAL_OVERLAP_M}

    def reset(e):
        axes, center = stock_reset(e)
        shift = np.asarray(plan["changes"].get("plate_delta_tcp_m", (0., 0., 0.)), dtype=float)
        shift += [-.005, .000325, 0.]
        center = center + e.tcp("left")[:3, :3] @ shift
        if plan["group"] == "hold_pose":
            delta = perturb_open_wrist(e, plan, miss)
            axes, center = delta[:3, :3] @ axes, delta[:3, :3] @ center + delta[:3, 3]
        return axes, center

    def guard(e):
        if not hasattr(e, "place_mesh_guard"):
            e.place_mesh_guard = build_mesh_guard(e)
        depth, mesh = mesh_clearance_m(e, e.place_mesh_guard)
        audit["samples"] += 1
        if depth > audit["maximum_overlap_m"]:
            audit.update(maximum_overlap_m=float(depth), mesh=mesh, tick=e.tick, phase=e.phase)
        if depth > MAX_VISUAL_OVERLAP_M:
            raise miss(f"Visible plate overlap {1e3 * depth:.3f} mm: {mesh}")
        if depth > .00016 and e.carry and getattr(e, "place_touch_preload", 0.) > .752:
            e.place_touch_preload = max(.752, e.place_touch_preload - .00045)
            e.dc.set_dof_position_target(e.dof("left_gripper_joint"), e.place_touch_preload)
            audit["minimum_contact_pinch_target_rad"] = e.place_touch_preload
        stock_guard(e)

    with patch.multiple(environment, reset_plate_pose=reset, reset_preload=PINCH_TARGET_RAD, check_fingers=guard):
        yield


def episode(case, plan):
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "multi_gpu": False})
    result = {"task": "place", "group": plan["group"], "slot": plan["slot"], "seed": plan["seed"],
              "active_hand": "left", "right_view": "E", "passed": False,
              "holder_rail_rest_offset_m": RAIL_CONTACT_REST_M}
    miss_type = ()
    try:
        from agent_loop.history import EpisodeHistory
        from env.controller.simulator_core import Miss, fk, pose, transform
        from env.env import ENV, TASK_CONFIG
        from experts import handoff
        from outside_wall_transfer import OutsideTransfer

        miss_type = Miss
        scene = make_layer(ENV / "sim/stations/handoff.usda", case, plan,
                           C1 / "AILAB_Competition_Assets/competition.usda")
        calibrate_side_pinch(scene)

        def run(e):
            expert = BatchPlace(e, plan, result, Miss, pose, transform, EpisodeHistory, fk)
            e.record, e.snapshot = expert.record, expert.snapshot
            try:
                expert.start()
                cameras = define_outer_cameras(e)
                capture = TimedCapture(e, Miss)
                with patch.object(e, "ticks", new=capture.advance):
                    expert.direct_place()
            except Exception:
                result["stopped_phase"] = e.phase
                raise
            plate_index = next(i for i, prim in enumerate(capture.prims) if str(prim.GetPath()) == e.plate)
            axial = np.asarray([frame[plate_index, :3, 3] for frame, name in zip(capture.frames, capture.labels)
                                if name == AXIAL_PHASE])
            seat, orientation = holder_geometry(e)
            xyz = (axial - seat) @ orientation.as_matrix()
            travel, cross, lift = float(np.ptp(xyz[:, 1])), float(np.max(np.abs(xyz[:, 0]))), float(np.ptp(xyz[:, 2]))
            if travel < .07 or cross > .005 or lift > .005 or not np.all(np.diff(capture.ticks) == STEP_TICKS):
                raise Miss(f"Measured longitudinal approach failed: {travel:.4f}/{cross:.4f}/{lift:.4f} m")
            result["axial_travel"] = {"longitudinal_m": travel, "max_lateral_error_m": cross, "height_range_m": lift}
            result["holder_pose_world"] = {"xyz_m": seat.tolist(), "quat_xyzw": orientation.as_quat().tolist()}
            if "recovery" in plan:
                recovery = result["recovery"]
                if plan["group"] == "release":
                    validate_release(expert)
                recovery["success"] = True
            result["right_wrist_fixed"] = {"view": "E", "camera_prim": expert.camera_path,
                                          "max_translation_m": expert.max_camera_shift,
                                          "max_rotation_deg": expert.max_camera_turn}
            result.update(physical_passed=True, passed=True)
            export_media(e, case, result, capture, cameras[0], expert.camera_path, expert.flags)

        with calibrated_handoff(plan, result, OutsideTransfer, Miss):
            handoff.run(app, list(TASK_CONFIG).index("handoff"), case, policy=run)
        storage.save_json(case / "result.json", result)
        return 0
    except Exception as error:
        physical = isinstance(error, miss_type)
        result.update(passed=False, reason=str(error), trace=traceback.format_exc(),
                      physical_failure=physical, export_error=result.get("physical_passed", False) and not physical)
        storage.save_json(case / "result.json", result)
        traceback.print_exc()
        return 2
    finally:
        app.close()


def validate(case, plan):
    from c1_110_publish import validate_episode

    result = validate_episode(case, plan)
    if (result.get("physical_passed") is not True or result["active_hand"] != "left"
            or not result["initial"]["left_grasp_verified"] or not result["first_landing"]["bed_contacts"]
            or not 0. <= result["xy_error_m"] <= .002 or result["final_drift_m"] > .001):
        raise ValueError("The sample did not satisfy physical seating and side-pinch requirements")
    if (result["visible_mesh_audit"]["samples"] < 100
            or not 0. <= result["visible_mesh_audit"]["maximum_overlap_m"] <= MAX_VISUAL_OVERLAP_M
            or result["right_wrist_fixed"]["max_translation_m"] > .002
            or result["right_wrist_fixed"]["max_rotation_deg"] > .25):
        raise ValueError("Geometry overlap or fixed E observation failed")
    try:
        with ZipFile(case / "timed_motion.npz") as motion:
            if not {"frames.npy", "paths.npy", "ticks.npy", "phases.npy"} <= set(motion.namelist()):
                raise ValueError("Missing original-rate continuous trajectory")
    except BadZipFile as error:
        raise ValueError("Invalid original-rate continuous trajectory archive") from error
    rows = [json.loads(line) for line in (case / "turns.jsonl").read_bytes().splitlines()]
    if any(row["action"].get("hand", "left") != "left" or type(row.get("supervise")) is not bool for row in rows):
        raise ValueError("An action is not a left-hand action with a valid supervision annotation")
    masked = [i for i, row in enumerate(rows) if not row["supervise"]]
    if "recovery" in plan:
        actual = result["recovery"]
        if (not masked or actual["kind"] != plan["group"] or actual["observed"] is not True
                or actual["success"] is not True or actual["injected_steps"] != masked
                or actual["first_recovery_step"] != masked[-1] + 1 or masked[-1] >= len(rows) - 2):
            raise ValueError("Recovery evidence or supervision mask is incomplete")
    elif masked:
        raise ValueError("Randomized nominal trajectories cannot contain injected actions")
    cameras = storage.read_json(case / "lighting.json")["cameras"]
    paths = result["observation_camera_prims"]
    if (set(cameras) != {"head", "left_wrist", "right_wrist"} or cameras["head"]["mean_luma"] < 45
            or any(view["mean_luma"] < 22 or view["highlight_fraction"] > .50 for view in cameras.values())
            or not paths["left_wrist"].endswith("/ExteriorPlaceCamera1")
            or paths["right_wrist"] != result["right_wrist_fixed"]["camera_prim"]):
        raise ValueError("The episode is missing correctly exposed head, exterior-left or E observations")
    return result, rows


def launch(case, plan_file):
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "episode", str(case), str(plan_file)]
    with case.with_suffix(".log").open("w", encoding="utf8") as log:
        try:
            return subprocess.run(command, cwd=SOURCE, stdout=log, stderr=subprocess.STDOUT, timeout=1500).returncode
        except subprocess.TimeoutExpired:
            return 124


def publish_if_complete():
    import fcntl

    marker = DATASET / "_SUCCESS.json"
    with (LOCKS / "publish.lock").open("a", encoding="utf8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if marker.is_file():
            return True
        groups = {name: [DATASET / name / f"sample_{slot:02}" for slot in range(SHOTS)] for name in GROUPS}
        if any(not all((folder / "result.json").is_file() for folder in folders) for folders in groups.values()):
            return False
        counts = dict.fromkeys(GROUPS, SHOTS)
        storage.save_json(marker, {"task": "place", "policy": "left_side_pinch_v16", "episodes": sum(counts.values()),
                                   "per_group": counts, "manipulator": "left", "right_view": "E"})
        return True


def collect_group(group, slots, reserves=RESERVES):
    import fcntl

    LOCKS.mkdir(parents=True, exist_ok=True)
    progress = HERE / "slots"
    progress.mkdir(exist_ok=True)
    failures = []
    with patch.multiple(storage, HERE=HERE, DATASET=DATASET, parameters=parameters, validate=validate, launch=launch):
        for slot in slots:
            key = f"{group}_{slot:02}"
            with (LOCKS / f"{key}.lock").open("a", encoding="utf8") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                print("START_SLOT", key, flush=True)
                outcome = storage.collect_slot(group, slot, reserves=reserves)
                storage.save_json(progress / f"{key}.json", {"group": group, "slot": slot, "outcome": outcome})
                print("FINISH_SLOT", key, outcome, flush=True)
                if outcome != "published":
                    failures.append(key)
    complete = publish_if_complete()
    print("BATCH_COMPLETE" if complete else "SHARD_FINISHED", group, slots, "unfilled", failures, flush=True)
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    shard = commands.add_parser("group")
    shard.add_argument("group", choices=GROUPS)
    shard.add_argument("--slots", nargs="+", required=True, type=int, choices=range(SHOTS))
    shard.add_argument("--reserves", type=int, choices=range(RESERVES + 1), default=RESERVES)
    worker = commands.add_parser("episode")
    worker.add_argument("case", type=Path)
    worker.add_argument("plan", type=Path)
    args = parser.parse_args()
    if args.mode == "group":
        if len(set(args.slots)) != len(args.slots):
            shard.error("--slots must be distinct")
        return collect_group(args.group, args.slots, args.reserves)
    sys.argv = sys.argv[:1]
    return episode(args.case.resolve(), storage.read_json(args.plan))


if __name__ == "__main__":
    sys.exit(main())
