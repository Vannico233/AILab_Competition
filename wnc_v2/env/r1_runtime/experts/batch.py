"""Collect and publish one disjoint shard of the four-task strong-light dataset."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from env.env import ROLLOUT, TASK_CONFIG
from env.variations import parameters


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def validate(folder, plan):
    """Check every decision, including the terminal observation, before publishing."""
    result = read_json(folder / "result.json")
    if not result["passed"] or read_json(folder / "variation.json") != plan:
        raise ValueError(f"Invalid result or seed in {folder}")
    rows = [json.loads(s) for s in (folder / "turns.jsonl").read_text(encoding="utf8").splitlines()]
    if not rows or len(rows) != result["recorded_decisions"] or rows[-1]["action"] != {"op": "done"}:
        raise ValueError(f"Incomplete trajectory in {folder}")
    for i, row in enumerate(rows):
        expected = [f"{camera}/{i:03}.jpg" for camera in ROLLOUT["cameras"]]
        if row["rgb"] != expected or not row["context"] or not row["action"]:
            raise ValueError(f"Incomplete decision {folder}:{i}")
        for name in expected:
            with (folder / name).open("rb") as image:
                if image.read(2) != b"\xff\xd8":
                    raise ValueError(f"Invalid JPEG {folder / name}")
                image.seek(-2, 2)
                if image.read() != b"\xff\xd9":
                    raise ValueError(f"Truncated JPEG {folder / name}")


def entry(root, task, slot):
    return root / "dataset/strong_light_110" / task / f"{parameters(task, slot)['split']}_{slot:03}"


def publish(folder, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink() and dest.resolve() == folder.resolve():
        return
    dest.symlink_to(os.path.relpath(folder.resolve(), dest.parent), target_is_directory=True)


def collect_slot(root, task, slot):
    dest = entry(root, task, slot)
    if dest.exists():
        seed = read_json(dest / "variation.json")
        validate(dest, parameters(task, slot, seed.get("reserve", 0)))
        return True
    attempts = root / "batches/strong_light_110/attempts" / task / f"slot_{slot:03}"
    attempts.mkdir(parents=True, exist_ok=True)
    for reserve in range(6):
        plan = parameters(task, slot, reserve)
        physical_failure = False
        for retry in range(2):
            case = attempts / f"seed_{plan['seed']}_try_{retry}"
            report = case / "result.json"
            if not case.exists():
                command = [sys.executable, "-u", "-m", "experts.collect", task, str(case),
                           "--slot", str(slot), "--reserve", str(reserve)]
                with case.with_suffix(".log").open("w") as log:
                    run = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                    try:
                        run.wait(timeout=1200)
                    except subprocess.TimeoutExpired:
                        run.kill()
                        run.wait()
            if not report.is_file():
                continue
            result = read_json(report)
            if result.get("passed"):
                try:
                    validate(case, plan)
                except (OSError, KeyError, ValueError) as error:
                    print(error, flush=True)
                    continue
                publish(case, dest)
                return True
            if not result.get("export_error") and result.get("phase") and result.get("recorded_decisions"):
                physical_failure = True
                break
        if not physical_failure:
            return False
    return False


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("task", choices=TASK_CONFIG)
    parser.add_argument("shard", type=int, choices=range(4))
    args = parser.parse_args()
    root = args.root.resolve()
    logs = root / "batches/strong_light_110/shards"
    logs.mkdir(parents=True, exist_ok=True)
    name = f"{args.task}_{args.shard}"
    failed = []
    with (logs / f"{name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for slot in range(5 + args.shard, 110, 4):
            try:
                passed = collect_slot(root, args.task, slot)
            except (ValueError, OSError, KeyError) as error:
                print(error, flush=True)
                passed = False
            print(f"{args.task} {slot:03} {'published' if passed else 'missing'}", flush=True)
            if not passed:
                failed.append(slot)
        (logs / f"{name}.json").write_text(json.dumps({"missing_slots": failed}))
    if failed:
        raise SystemExit(f"Missing slots: {failed}")


if __name__ == "__main__":
    main()
