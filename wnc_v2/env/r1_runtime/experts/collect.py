"""Collect one trajectory with the accepted expert and render its decision states."""
import argparse
import json
from pathlib import Path

from env.env import Cameras, TASK_CONFIG, selected_episode


class Recording:
    """Keep one pre-action pose and a verified physical-state history per decision."""

    def record(self, action):
        import numpy as np

        count = len(self.actions)
        super().record(action)
        if count == len(self.actions):
            return
        row = self.actions[-1]
        task = tuple(TASK_CONFIG)[self.task]
        raw = dict(row["context"], task=TASK_CONFIG[task]["instruction"])
        state = self.history.observe(raw, self.previous)
        self.previous = action
        cache = self.G.XformCache()
        poses = np.stack([np.asarray(cache.GetLocalToWorldTransform(p)).T for p in self.prims])
        self.decisions.append((row["tick"], state, action, poses.astype("float32")))

    def snapshot(self):
        import numpy as np
        from scipy.spatial.transform import Rotation

        super().snapshot()
        if hasattr(self, "initial_fixed"):
            poses = self.frames[-1][self.fixed_indices]
            baseline = self.initial_fixed
            self.drift = max(self.drift, np.linalg.norm(poses[:, :3, 3] - baseline[:, :3, 3], axis=1).max())
            rotation = poses[:, :3, :3] @ baseline[:, :3, :3].transpose(0, 2, 1)
            self.turn = max(self.turn, np.degrees(Rotation.from_matrix(rotation).magnitude()).max())


def finish(e, case, result):
    import numpy as np

    result.update(phase=e.phase, max_fixed_translation_m=float(e.drift), max_fixed_rotation_deg=float(e.turn))
    if e.frames:
        np.savez_compressed(
            case / "motion.npz",
            frames=e.frames,
            paths=[str(p.GetPath()) for p in e.prims],
            ticks=e.times,
            labels=e.labels,
        )
    try:
        result["recorded_decisions"] = len(getattr(e, "decisions", ()))
        if result["recorded_decisions"]:
            e.decision_prims = e.prims
            render_decisions(e, case)
    except Exception as exc:
        result["export_error"] = str(exc)
        result.update(passed=False)
        result.setdefault("reason", f"Could not export the trajectory: {exc}")
        raise
    finally:
        (case / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


def render_decisions(e, folder):
    import numpy as np
    from pxr import Sdf, Usd, UsdUtils

    paths = [p.GetPath() for p in e.decision_prims]
    stage = Usd.Stage.Open(UsdUtils.FlattenLayerStack(e.stage))
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        e.P.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
        xform = e.G.Xformable(prim)
        xform.MakeMatrixXform()
        xform.SetResetXformStack(True)
    scene = folder / "camera_replay.usdc"
    if not stage.GetRootLayer().Export(str(scene)):
        raise OSError(scene)
    e.timeline.stop()
    e.app.update()
    if not e.ctx.open_stage(str(scene)):
        raise RuntimeError(f"Could not open {scene}")
    for _ in range(10):
        e.app.update()
    e.stage = e.ctx.get_stage()
    layer = e.stage.GetRootLayer()
    attrs = [layer.GetAttributeAtPath(p.AppendProperty("xformOp:transform")) for p in paths]
    cameras = Cameras(e)
    try:
        with (folder / "turns.pending").open("w", encoding="utf8") as out:
            for i, (tick, state, action, poses) in enumerate(e.decisions):
                with Sdf.ChangeBlock():
                    for attr, pose in zip(attrs, poses):
                        attr.default = e.gf.Matrix4d(np.asarray(pose).T.tolist())
                images = cameras.capture(folder, i, paused=True)
                rgb = [p.relative_to(folder).as_posix() for p in images]
                out.write(
                    json.dumps(dict(tick=tick, context=state, rgb=rgb, action=action), allow_nan=False) + "\n"
                )
        (folder / "turns.pending").replace(folder / "turns.jsonl")
    finally:
        cameras.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASK_CONFIG)
    parser.add_argument("output", type=Path)
    parser.add_argument("--slot", type=int, choices=range(110), metavar="0..109")
    parser.add_argument("--reserve", type=int, default=0, help="Reproduce a recorded reserve seed")
    args = parser.parse_args()
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "multi_gpu": False})
    try:
        args.output.mkdir(parents=True, exist_ok=False)
        result = selected_episode(app, args.task, args.output, slot=args.slot, reserve=args.reserve)
        if not result["passed"]:
            raise RuntimeError(result.get("reason", "Expert trajectory failed"))
    finally:
        app.close()


if __name__ == "__main__":
    main()
