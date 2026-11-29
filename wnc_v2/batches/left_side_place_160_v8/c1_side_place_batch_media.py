"""Export training images and continuous motion for a C1 side-place episode."""

from pathlib import Path
from unittest.mock import patch

import numpy as np


PHYSICS_HZ = 120
MOTION_FPS = 24


def export_media(e, case, result, capture, exterior_camera_path, right_camera_path, flags):
    """Preserve the training collector's replay and camera schema for this episode."""
    from c1_place_expert import annotate_turns, write_result
    from c1_place_lighting import install_camera_profile
    from experts import collect

    case = Path(case).resolve()
    camera_paths = {
        "head": f"{e.index['R1', 'head_link2']}/SftCamera",
        "left_wrist": str(exterior_camera_path),
        "right_wrist": str(right_camera_path),
    }
    substitutes = {
        f"{e.index['R1', 'left_wrist_camera_link']}/SftCamera": camera_paths["left_wrist"],
        f"{e.index['R1', 'right_wrist_camera_link']}/SftCamera": camera_paths["right_wrist"],
    }

    try:
        if not e.decisions or len(e.decisions) != len(flags):
            raise ValueError("Place decisions and supervision flags do not match")
        for path in camera_paths.values():
            if not e.G.Camera.Get(e.stage, path):
                raise RuntimeError(f"Missing Place camera {path}")

        frame_count = len(capture.frames)
        if not frame_count or len(capture.labels) != frame_count or not np.array_equal(
            capture.ticks, np.arange(frame_count) * (PHYSICS_HZ // MOTION_FPS)
        ):
            raise ValueError(f"Place motion does not contain a complete {MOTION_FPS} Hz sample sequence")
        pending = case / "timed_motion.pending"
        with pending.open("wb") as output:
            np.savez_compressed(output, frames=capture.frames, paths=[str(p.GetPath()) for p in capture.prims],
                                ticks=capture.ticks, phases=capture.labels)
        pending.replace(case / "timed_motion.npz")

        result["observation_camera_prims"] = camera_paths
        result["timed_motion"] = {"file": "timed_motion.npz", "fps": MOTION_FPS, "frames": frame_count}

        # Reuse the collector's head calibration, exposure, rendering and JPEG layout.
        with patch.object(collect, "Cameras", collect.Cameras):
            install_camera_profile(collect, profile="place")
            calibrated_cameras = collect.Cameras

            def place_cameras(episode):
                create = episode.rep.create
                original_render_product = create.render_product

                def render_product(camera, *args, **kwargs):
                    path = substitutes.get(str(camera), camera)
                    return original_render_product(path, *args, **kwargs)

                with patch.object(create, "render_product", render_product):
                    return calibrated_cameras(episode)

            collect.Cameras = place_cameras
            collect.finish(e, case, result)

        annotate_turns(case, flags)
        result["unsupervised_steps"] = [index for index, flag in enumerate(flags) if not flag]
        result["supervised_decisions"] = sum(flags)
    except Exception as error:
        result.update(passed=False, export_error=str(error))
        result.setdefault("reason", f"Could not export the Place trajectory: {error}")
        raise
    finally:
        write_result(case, result)
