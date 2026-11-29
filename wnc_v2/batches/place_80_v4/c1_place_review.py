"""Publish an offline inspection page with three original Place camera views."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

GROUPS = {
    "station": "随机初始化 · 机器人站位",
    "hold_pose": "随机初始化 · 右臂末端 6D",
    "grasp_offset": "随机初始化 · 夹持偏差",
    "fixture": "随机初始化 · 板座位姿",
    "lateral": "失误恢复 · 横向走偏",
    "yaw": "失误恢复 · 偏航没对齐",
    "rim": "失误恢复 · 提前下探碰边",
    "release": "失误恢复 · 提前松爪并重抓",
}


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")


def build(cases, dest, parameters, validate):
    from agent_loop.loop import Conversation
    from env.env import TASK_CONFIG

    _, _, first = cases[0]
    initial = json.loads((first/"turns.jsonl").read_bytes().splitlines()[0])
    TASK_CONFIG["place"] = {"initial_wrist": "right", "instruction": initial["context"]["task"]}

    def render(item):
        group, slot, path = item
        plan = json.loads((path/"variation.json").read_bytes())
        result, rows = validate(path, parameters(group, slot, plan.get("reserve", 0)))
        conversation = Conversation("place")
        frames = []
        for row in rows:
            current = conversation.observe(row["context"], row["rgb"])
            prompt = json.loads(current[-1]["content"][0]["text"])
            conversation.reply(row["action"])
            images = []
            for filename in row["rgb"]:
                data = (path/filename).read_bytes()
                with Image.open(io.BytesIO(data)) as image:
                    image.load()
                images.append(base64.b64encode(data).decode("ascii"))
            frames.append({"tick": row["tick"], "images": images, "prompt": prompt,
                           "action": row["action"], "supervise": row["supervise"]})
        identifier = f"{group}_{slot:02}"
        entry = {"id": identifier, "seed": plan["seed"], "slot": slot, "steps": len(frames),
                 "injected": sum(not frame["supervise"] for frame in frames)}
        lighting = json.loads((path/"lighting.json").read_bytes())
        script = f"receive({encode(identifier)},{encode({'plan':plan,'result':result,'lighting':lighting,'frames':frames})});"
        return group, entry, script

    template = Path(__file__).with_name("c1_place_review.html").read_text(encoding="utf8")
    if template.count("__CATALOG__") != 1:
        raise ValueError("Viewer catalog placeholder missing")
    dest.parent.mkdir(parents=True, exist_ok=True)
    pending = Path(tempfile.mkdtemp(dir=dest.parent,prefix=".place_80_"))
    try:
        archive_path = pending/"place_80_html.zip"
        catalog = {group: {"name": name, "entries": []} for group, name in GROUPS.items()}
        with ThreadPoolExecutor(max_workers=4) as pool, ZipFile(archive_path,"w",ZIP_DEFLATED,compresslevel=2) as archive:
            for start in range(0,len(cases),4):
                for group, entry, script in pool.map(render, cases[start:start+4]):
                    catalog[group]["entries"].append(entry)
                    archive.writestr(f"episodes/{entry['id']}.js",script)
            if any(len(row["entries"]) != 10 for row in catalog.values()):
                raise ValueError("Expected ten accepted cases per group")
            archive.writestr("index.html",template.replace("__CATALOG__",encode(catalog)))
        with ZipFile(archive_path) as archive:
            archive.extractall(pending)
        digest = hashlib.sha256()
        with archive_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4*1024*1024), b""):
                digest.update(chunk)
        totals = {g: len(row["entries"]) for g,row in catalog.items()}
        steps = sum(e["steps"] for row in catalog.values() for e in row["entries"])
        receipt = {"task":"place","episodes":len(cases),"per_group":totals,"decisions":steps,
                   "archive_sha256":digest.hexdigest(),"archive":str(dest/"place_80_html.zip"),
                   "html":str(dest/"index.html")}
        (pending/"receipt.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding="utf8")
        if dest.exists():
            raise FileExistsError(dest)
        pending.rename(dest)
        print(json.dumps(receipt,ensure_ascii=False),flush=True)
        return receipt
    finally:
        if pending.exists():
            shutil.rmtree(pending)

