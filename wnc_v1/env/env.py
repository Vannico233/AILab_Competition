"""Packaged R1 resets, camera observations and simulation lifecycle."""
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / "env"
TASK_CONFIG = json.loads((ENV / "config/tasks.json").read_text(encoding="utf8"))
ROLLOUT = json.loads((ENV / "config/rollout.json").read_text())
SYSTEM = (ENV / "system_prompt.txt").read_text(encoding="utf8").strip()


def selected_episode(app, task, folder, policy=None, slot=None, reserve=0):
    """Run the selected expert, or give a policy control immediately after its reset."""
    for source in (ROOT / "experts/implementation", ENV / "controller"):
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
    config = TASK_CONFIG[task]
    module = importlib.import_module(config["expert"])
    index = list(TASK_CONFIG).index(task)
    if slot is not None:
        from env.variations import make_layer, parameters
        folder = Path(folder).resolve()
        make_layer(ENV / "sim/stations" / (task + ".usda"), folder, parameters(task, slot, reserve))
    return module.run(app, index, Path(folder).resolve(), policy=policy)


class Cameras:
    """Render three synchronized, zero-time RGB observations from the batch rig."""

    def __init__(self, episode):
        import numpy as np
        from pxr import UsdGeom

        self.e = episode
        stage = episode.stage
        session = stage.GetSessionLayer()
        if not stage.GetPrimAtPath("/World/LabFill/Ceiling"):
            if episode.timeline.is_playing():
                raise RuntimeError("Strong lighting must be composed before physics starts")
            session.subLayerPaths.insert(0, str(ENV / "sim/full_light_setup.usda"))
        stage.SetEditTarget(session)
        rig = json.loads((ENV / "config/head_camera.json").read_text())
        self.products = []
        for name in ("head_link2", "left_wrist_camera_link", "right_wrist_camera_link"):
            path = episode.index["R1", name] + "/SftCamera"
            cam = UsdGeom.Camera.Get(stage, path)
            if not cam:
                raise RuntimeError(f"Missing calibrated camera {path}")
            if name == "head_link2":
                transform = np.asarray(rig["local_camera_to_head"]).T
                UsdGeom.Xformable(cam).MakeMatrixXform().Set(episode.gf.Matrix4d(transform.tolist()))
                cam.GetFocalLengthAttr().Set(rig["focal_length_mm"])
                cam.GetHorizontalApertureAttr().Set(36.0)
            prod = episode.rep.create.render_product(path, tuple(ROLLOUT["image_size"]))
            rgb = episode.rep.AnnotatorRegistry.get_annotator("rgb")
            rgb.attach([prod.path])
            self.products.append((prod, rgb))

    def capture(self, folder, step, *, paused):
        import numpy as np
        from PIL import Image

        for _ in range(2):
            self.e.rep.orchestrator.step(delta_time=0, rt_subframes=4, pause_timeline=paused)
        paths = []
        for name, (_, rgb) in zip(ROLLOUT["cameras"], self.products):
            pixels = np.asarray(rgb.get_data())
            if pixels.shape != (288, 384, 4):
                raise RuntimeError(f"Invalid {name} frame: {pixels.shape}")
            path = folder / name / f"{step:03d}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels[:, :, :3]).save(path, quality=90)
            paths.append(path.resolve())
        return paths

    def close(self):
        for product, annotator in self.products:
            try:
                annotator.detach([product.path])
            except TypeError as exc:
                if "Invalid NodeObj" not in str(exc):
                    raise
            product.destroy()


class ArmEnvironment:
    """Public per-decision state and actions after the independent station reset."""

    def __init__(self, episode, task, folder):
        self.e, self.task, self.folder = episode, task, folder
        self.cameras = Cameras(episode)

    def observe(self, step, wrist):
        state = self.e.decision_context(wrist)
        state["task"] = TASK_CONFIG[self.task]["instruction"]
        return state, self.cameras.capture(self.folder, step, paused=False)

    def execute(self, action):
        from env.controller.arms import execute

        execute(self.e, action)
