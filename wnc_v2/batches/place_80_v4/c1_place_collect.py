"""Collect eight balanced Place groups and publish the review once all pass."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import uuid

HERE = Path(__file__).resolve().parent
C1 = HERE.parents[1]
SOURCE = C1 / "env/r1_runtime"
DATASET = C1 / "dataset/place_80"
SHOTS = 10
RESERVES = 8
CAMERAS = ("head", "left_wrist", "right_wrist")
sys.path.insert(0, str(SOURCE))
sys.path.insert(1, str(HERE.parent))

from c1_place_variations import GROUPS, make_layer, parameters


def read_json(path):
    return json.loads(path.read_bytes())


def save_json(path, value):
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    pending.replace(path)


def episode(task_plan, case):
    """Run the calibrated model and camera stack in an isolated Kit process."""
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "multi_gpu": False})
    try:
        from c1_place_lighting import install_camera_profile
        from experts import collect
        install_camera_profile(collect, profile="place",
                               probe=task_plan["slot"] == 0 and task_plan["group"] == "hold_pose")
        make_layer(SOURCE/"env/sim/stations/handoff.usda", case, task_plan,
                   C1/"AILAB_Competition_Assets/competition.usda")
        from c1_place_expert import run
        result = run(app, case, task_plan)
        if not (case / "result.json").is_file():
            save_json(case / "result.json", result)
        return 0 if result.get("passed") else 2
    except Exception as error:
        if not (case / "result.json").is_file():
            save_json(case / "result.json",
                      {"task": "place", "passed": False, "reason": str(error), "trace": traceback.format_exc(),
                       "physical_failure": type(error).__name__ == "Miss"})
        traceback.print_exc()
        return 2
    finally:
        app.close()


def validate(case, plan):
    """Check original camera observations and masks before atomic publication."""
    from c1_110_publish import validate_episode
    result = validate_episode(case, plan)
    rows = [json.loads(line) for line in (case/"turns.jsonl").read_bytes().splitlines()]
    if any(type(row.get("supervise")) is not bool for row in rows) or not rows[-1]["supervise"]:
        raise ValueError("Missing per-decision supervision annotations")
    bad = [index for index, row in enumerate(rows) if not row["supervise"]]
    recovery = plan["group"] in GROUPS[4:]
    if recovery and (not bad or not any(row["supervise"] for row in rows[bad[-1]+1:-1])):
        raise ValueError("Missing actual intervention or correction")
    if not recovery and bad:
        raise ValueError("Direct trajectory has injected actions")
    initial = result["initial"]
    if initial["right_grasp_verified"] is not True:
        raise ValueError("No verified initial right-hand grasp")
    if recovery:
        evidence = result["recovery"]
        if (evidence["kind"] != plan["group"] or evidence["observed"] is not True or evidence["success"] is not True
                or evidence["injected_steps"] != bad or evidence["first_recovery_step"] != bad[-1]+1):
            raise ValueError("Recovery evidence does not match the recorded actions")
        if plan["group"] == "rim" and not evidence.get("rim_contacts"):
            raise ValueError("No measured early rim contact")
        if plan["group"] == "release" and evidence.get("regrasp_verified") is not True:
            raise ValueError("No measured regrasp after release")
    if result.get("xy_error_m", float("inf")) > .005 or not result.get("holder_support_contacts"):
        raise ValueError("Plate did not meet the 5 mm seating tolerance")
    lighting = read_json(case/"lighting.json")
    cameras = lighting["cameras"]
    if lighting["profile"] != "place" or set(cameras) != set(CAMERAS):
        raise ValueError("Missing fixed lighting profile or camera checks")
    if cameras["head"]["mean_luma"] < 45 or any(
        view["mean_luma"] < 22 or view["highlight_fraction"] > .50 for view in cameras.values()
    ):
        raise ValueError("First camera observations are too dark or clipped")
    return result, rows


def launch(case, plan_file):
    with case.with_suffix(".log").open("w", encoding="utf8") as log:
        run = subprocess.Popen([sys.executable, "-u", str(__file__), "episode", str(case), str(plan_file)],
                               cwd=SOURCE, stdout=log, stderr=subprocess.STDOUT)
        try:
            return run.wait(timeout=1200)
        except subprocess.TimeoutExpired:
            run.kill()
            run.wait()
            return 124


def collect_slot(group, slot, reserves=RESERVES):
    dest = DATASET/group/f"sample_{slot:02}"
    if dest.exists():
        actual = read_json(dest/"variation.json")
        validate(dest, parameters(group, slot, actual.get("reserve", 0)))
        return "published"
    work = HERE/"work"/group/f"sample_{slot:02}"
    work.mkdir(parents=True, exist_ok=True)
    dest.parent.mkdir(parents=True, exist_ok=True)

    def process(case, plan):
        report = case/"result.json"
        if not report.is_file():
            return None
        result = read_json(report)
        if result.get("passed"):
            validate(case, plan)
            case.rename(dest)
            return "published"
        if result.get("physical_failure") and not result.get("export_error"):
            print(f"{group}/{slot:02} seed {plan['seed']} physical failure: {result.get('reason')}",flush=True)
            return "physical_failure"
        print(f"{group}/{slot:02} seed {plan['seed']} technical failure: {result.get('reason')}",flush=True)
        return None

    for reserve in range(reserves + 1):
        plan = parameters(group, slot, reserve)
        steps = []
        for candidate in sorted(work.glob(f"{plan['seed']}_*")):
            if candidate.is_dir():
                try:
                    steps.append(process(candidate, plan))
                except (OSError, KeyError, ValueError) as error:
                    print(f"preexisting {candidate.name}: {error}", flush=True)
                if "published" in steps:
                    return "published"
        if "physical_failure" in steps:
            continue
        for _ in range(2):
            case = work/f"{plan['seed']}_{uuid.uuid4().hex[:10]}"
            case.mkdir()
            plan_file = case/"variation.json"
            save_json(plan_file, plan)
            status = launch(case, plan_file)
            try:
                outcome = process(case, plan)
            except (OSError, KeyError, ValueError) as error:
                print(f"{group}/{slot:02} seed {plan['seed']}: {error}", flush=True)
                outcome = None
            if outcome == "published":
                return outcome
            if outcome == "physical_failure":
                break
            print(f"{group}/{slot:02} seed {plan['seed']} unusable export, exit {status}",flush=True)
        else:
            return "technical_failure"
    return "physical_failure"


def publish_review():
    import fcntl
    from c1_place_review import build

    cases = [(group, slot, DATASET/group/f"sample_{slot:02}") for group in GROUPS for slot in range(SHOTS)]
    if not all(path.is_dir() for _, _, path in cases):
        return False
    with (HERE.parent/"place_80_v2/review.lock").open("a", encoding="utf8") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        marker = DATASET/"_SUCCESS.json"
        destination = C1/"review/place_80"
        if marker.is_file() and (destination/"place_80_html.zip").is_file():
            return True
        if (destination/"receipt.json").is_file() and (destination/"place_80_html.zip").is_file():
            receipt = read_json(destination/"receipt.json")
        else:
            receipt = build(cases, destination, parameters, validate)
        if receipt["episodes"] != len(cases) or receipt["per_group"] != dict.fromkeys(GROUPS, SHOTS):
            raise RuntimeError("Place review receipt does not match the collection")
        save_json(marker, receipt)
        return True


def run_group(group, limit=SHOTS, reserves=RESERVES):
    import fcntl
    logs = HERE/"groups"
    logs.mkdir(exist_ok=True)
    outcomes = {}
    with (logs/f"{group}.lock").open("a", encoding="utf8") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        for slot in range(limit):
            print(f"{group}/{slot:02} start",flush=True)
            outcomes[str(slot)] = collect_slot(group, slot, reserves)
            save_json(logs/f"{group}.json",outcomes)
            print(f"{group}/{slot:02} {outcomes[str(slot)]}",flush=True)
            # The first accepted trajectory is the canary for the rest of its group.
            if outcomes[str(slot)] != "published":
                return 1
    complete = publish_review()
    print("PLACE 80 review published" if complete else "group complete",flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode",required=True)
    group = modes.add_parser("group")
    group.add_argument("name",choices=GROUPS)
    group.add_argument("--canary", action="store_true")
    trial = modes.add_parser("episode")
    trial.add_argument("case",type=Path)
    trial.add_argument("plan",type=Path)
    modes.add_parser("review")
    arguments = parser.parse_args()
    if arguments.mode == "group":
        return run_group(arguments.name, limit=1, reserves=2) if arguments.canary else run_group(arguments.name)
    if arguments.mode == "review":
        return 0 if publish_review() else 1
    sys.argv = sys.argv[:1]
    return episode(read_json(arguments.plan),arguments.case)


if __name__ == "__main__":
    status = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)

