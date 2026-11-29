"""Verify the complete C1 collection and publish its data-only mirror."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import shutil
import time
from zipfile import BadZipFile, ZipFile


TASKS = ("open", "retrieve", "close", "handoff")
CAMERAS = ("head", "left_wrist", "right_wrist")
IMAGE_SIZE = (384, 288)
SPLIT_COUNTS = {"train": 100, "validation": 5, "test": 5}
COMPLETION = "_SUCCESS.json"


def _read_json(path):
    with path.open(encoding="utf8") as src:
        return json.load(src)


def _write_json(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    with pending.open("w", encoding="utf8") as out:
        json.dump(value, out, ensure_ascii=False, allow_nan=False)
        out.write("\n")
    pending.replace(path)


def _jpeg(path, digest):
    from PIL import Image

    if path.is_symlink():
        raise ValueError(f"Camera image must be a regular file: {path}")
    with path.open("rb") as file:
        if file.read(2) != b"\xff\xd8":
            raise ValueError(f"Invalid JPEG: {path}")
        file.seek(-2, 2)
        if file.read() != b"\xff\xd9":
            raise ValueError(f"Truncated JPEG: {path}")
        file.seek(0)
        data = file.read() if digest else None
        with Image.open(io.BytesIO(data) if digest else file) as image:
            if image.format != "JPEG" or image.size != IMAGE_SIZE:
                raise ValueError(f"Expected {IMAGE_SIZE} JPEG: {path}")
            if digest:
                image.load()
    return hashlib.sha256(data).hexdigest() if digest else None


def validate_episode(folder, plan, *, checksums=None):
    """Return a valid result, or raise OSError, KeyError, or ValueError."""
    folder = Path(folder)
    result = _read_json(folder / "result.json")
    if (
        not isinstance(result, dict)
        or result.get("passed") is not True
        or result.get("task") != plan["task"]
        or _read_json(folder / "variation.json") != plan
    ):
        raise ValueError(f"Invalid physical result or sampling plan: {folder}")

    with (folder / "turns.jsonl").open(encoding="utf8") as source:
        rows = [json.loads(line) for line in source]
    if (
        not rows
        or type(result.get("recorded_decisions")) is not int
        or len(rows) != result["recorded_decisions"]
        or not isinstance(rows[-1], dict)
        or rows[-1].get("action") != {"op": "done"}
    ):
        raise ValueError(f"Incomplete decisions: {folder}")

    last_tick = 0
    for index, row in enumerate(rows):
        camera_files = [f"{name}/{index:03}.jpg" for name in CAMERAS]
        if (
            not isinstance(row, dict)
            or row.get("rgb") != camera_files
            or not isinstance(row.get("context"), dict)
            or not row["context"]
            or not isinstance(row.get("action"), dict)
            or not row["action"]
            or type(row.get("tick")) is not int
            or row["tick"] < last_tick
        ):
            raise ValueError(f"Bad decision {index}: {folder}")
        last_tick = row["tick"]
        digests = [_jpeg(folder / name, checksums is not None) for name in camera_files]
        if checksums is not None:
            checksums.append(digests)

    expected = {f"{index:03}.jpg" for index in range(len(rows))}
    for name in CAMERAS:
        if {image.name for image in (folder / name).iterdir()} != expected:
            raise ValueError(f"Camera directory does not match decisions: {folder / name}")

    for name, signature in (("seeded_start.usda", b"#usda"), ("camera_replay.usdc", b"PXR-USDC")):
        with (folder / name).open("rb") as layer:
            if layer.read(len(signature)) != signature:
                raise ValueError(f"Missing or invalid scene data: {folder / name}")
    try:
        with ZipFile(folder / "motion.npz") as motion:
            if not {"frames.npy", "paths.npy", "ticks.npy", "labels.npy"} <= set(motion.namelist()):
                raise ValueError(f"Incomplete motion data: {folder / 'motion.npz'}")
    except BadZipFile as exc:
        raise ValueError(f"Invalid motion data: {folder / 'motion.npz'}") from exc
    return result


def _episodes(dataset, parameters):
    for task in TASKS:
        for slot in range(sum(SPLIT_COUNTS.values())):
            plan = parameters(task, slot, 0)
            yield task, slot, dataset / task / f"{plan['split']}_{slot:03}"


def _build_manifest(dataset, episodes, parameters):
    verification = dataset / "verification"
    verification.mkdir(exist_ok=True)
    entries = []
    used_seeds = set()
    for task, slot, folder in episodes:
        stored = _read_json(folder / "variation.json")
        plan = parameters(task, slot, stored.get("reserve", 0))
        if plan["seed"] in used_seeds:
            raise ValueError(f"Duplicate seed in {folder}: {plan['seed']}")
        used_seeds.add(plan["seed"])
        checksums = []
        result = validate_episode(folder, plan, checksums=checksums)
        _write_json(verification / f"{task}_{slot:03}.json", checksums)
        entry = {
            "path": folder.relative_to(dataset).as_posix(),
            "task": task,
            "slot": slot,
            "split": plan["split"],
            "seed": plan["seed"],
            "steps": result["recorded_decisions"],
        }
        if "reserve" in plan:
            entry["reserve"] = plan["reserve"]
        entries.append(entry)

    expected = Counter({(task, split): count for task in TASKS for split, count in SPLIT_COUNTS.items()})
    if Counter((entry["task"], entry["split"]) for entry in entries) != expected:
        raise ValueError("The collection does not have the required split per task")

    manifest = dataset / "manifest.json"
    _write_json(manifest, {"cameras": list(CAMERAS), "episodes": entries})
    decisions = sum(entry["steps"] for entry in entries)
    return {
        "dataset": "c1_110",
        "episodes": len(entries),
        "per_task": dict(SPLIT_COUNTS),
        "decisions": decisions,
        "images": decisions * len(CAMERAS),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "source": str(dataset),
    }


def _verify_copy(source, pending, episodes):
    for task, slot, episode in episodes:
        case = pending / episode.relative_to(source)
        checksum_path = Path("verification") / f"{task}_{slot:03}.json"
        expected = _read_json(source / checksum_path)
        if _read_json(pending / checksum_path) != expected:
            raise OSError(f"Mirror checksum file mismatch: {checksum_path}")

        for step, digests in enumerate(expected):
            for camera, digest in zip(CAMERAS, digests):
                path = case / camera / f"{step:03}.jpg"
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise OSError(f"Mirror camera checksum mismatch: {path}")

        for path in episode.iterdir():
            if path.is_file() and path.stat().st_size != (case / path.name).stat().st_size:
                raise OSError(f"Mirror metadata size mismatch: {case / path.name}")


def _verify_completed_mirror(dataset, mirror, episodes):
    marker = mirror / COMPLETION
    if not marker.is_file():
        raise FileExistsError(f"Mirror already exists without a completion marker: {mirror}")
    metadata = _read_json(marker)
    digest = hashlib.sha256((dataset / "manifest.json").read_bytes()).hexdigest()
    if (
        metadata.get("dataset") != "c1_110"
        or metadata.get("source") != str(dataset)
        or metadata.get("episodes") != len(episodes)
        or metadata.get("manifest_sha256") != digest
        or hashlib.sha256((mirror / "manifest.json").read_bytes()).hexdigest() != digest
    ):
        raise FileExistsError(f"Mirror does not match the current collection: {mirror}")
    return metadata


def publish_if_ready(c1_root, parameters):
    """Publish once after all slots appear, with retries for interrupted copies."""
    import fcntl

    root = Path(c1_root).resolve()
    dataset = root / "dataset"
    episodes = tuple(_episodes(dataset, parameters))
    if not all(folder.is_dir() for _, _, folder in episodes):
        return False

    collection = root / "collection"
    collection.mkdir(exist_ok=True)
    with (collection / "publish.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False

        sibling = root.parent / "r1_refactor"
        if not sibling.is_dir():
            raise FileNotFoundError(f"Missing R1 project: {sibling}")
        mirror_parent = sibling / "dataset"
        mirror_parent.mkdir(exist_ok=True)
        mirror = mirror_parent / "c1_110"
        if mirror.is_dir() and not mirror.is_symlink():
            metadata = _verify_completed_mirror(dataset, mirror, episodes)
            _write_json(dataset / COMPLETION, metadata)
            return True
        if mirror.exists() or mirror.is_symlink():
            raise FileExistsError(f"Can't publish over {mirror}")

        metadata = _build_manifest(dataset, episodes, parameters)
        pending = mirror_parent / ".c1_110.pending"
        if pending.is_symlink():
            raise FileExistsError(f"Mirror staging path is a symlink: {pending}")
        for attempt in range(3):
            try:
                shutil.copytree(dataset, pending, dirs_exist_ok=True, ignore=shutil.ignore_patterns(COMPLETION))
                _verify_copy(dataset, pending, episodes)
                if hashlib.sha256((pending / "manifest.json").read_bytes()).hexdigest() != metadata["manifest_sha256"]:
                    raise OSError("Mirror manifest checksum mismatch")
                _write_json(pending / COMPLETION, metadata)
                pending.rename(mirror)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(15 * (attempt + 1))

        _write_json(dataset / COMPLETION, metadata)
        print(f"Published {metadata['episodes']} C1 episodes to {mirror}", flush=True)
    return True

