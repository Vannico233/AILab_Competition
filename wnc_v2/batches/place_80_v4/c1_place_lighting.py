"""Fixed RTX exposure and first-decision checks for C1 place capture."""

import json
from pathlib import Path

# The scene's authored post-processing values, normalized from USD layer data
# (e.g. rtx:post:tonemap:exposureTime) into Kit setting paths.
NATIVE_EXPOSURE = {
    "/rtx/post/histogram/enabled": False,
    "/rtx/post/tonemap/op": 6,
    "/rtx/post/tonemap/exposureTime": 1.0 / 60.0,
    "/rtx/post/tonemap/fNumber": 4.0,
    "/rtx/post/tonemap/filmIso": 160.0,
}

PROFILE_ISO = {
    "native": 160.0,
    "place_soft": 320.0,
    "place": 640.0,
    "place_bright": 1280.0,
}


def capture_profile(profile="place"):
    """Keep the original tone operator, shutter and f-stop, with a fixed ISO."""
    if profile not in PROFILE_ISO:
        raise ValueError(f"Unknown C1 lighting profile {profile!r}")
    return {**NATIVE_EXPOSURE, "/rtx/post/tonemap/filmIso": PROFILE_ISO[profile]}


def _kit_settings(settings):
    if settings is None:
        import carb.settings

        return carb.settings.get_settings()
    return settings


def _read_capture_settings(settings):
    paths = (*NATIVE_EXPOSURE, "/rtx/rendermode")
    return {path: settings.get(path) for path in paths}


def apply_capture_profile(profile="place", *, settings=None):
    """Set Kit exposure after opening the capture stage and return its readback."""
    requested = capture_profile(profile)
    kit = _kit_settings(settings)
    for path, value in requested.items():
        kit.set(path, value)
    return _read_capture_settings(kit)


def frame_metrics(paths):
    """Measure saved JPEGs in 8-bit luma without transforming the output files."""
    import numpy as np
    from PIL import Image

    report = {}
    for entry in paths:
        path = Path(entry)
        with Image.open(path) as image:
            luma = np.asarray(image.convert("L"))
            h, w = luma.shape
        middle = luma[h // 4 : h - h // 4, w // 4 : w - w // 4]
        p05, p50, p95 = np.percentile(luma, (5, 50, 95))
        report[path.parent.name] = {
            "mean_luma": round(float(luma.mean()), 3),
            "central_mean_luma": round(float(middle.mean()), 3),
            "p05_luma": round(float(p05), 3),
            "p50_luma": round(float(p50), 3),
            "p95_luma": round(float(p95), 3),
            "dark_fraction": round(float((luma <= 12).mean()), 6),
            "highlight_fraction": round(float((luma >= 250).mean()), 6),
        }
    return report


def install_camera_profile(collect, profile="place", *, probe=False):
    """Install the fixed profile on the frozen collector's Cameras class.

    Probe runs also record the first poses with defaults and with the authored
    exposure values. All three comparisons share the same composed scene and
    render products in the existing simulation process.
    """
    requested = capture_profile(profile)
    original = getattr(collect.Cameras, "_c1_base_cameras", collect.Cameras)

    class CaptureCameras(original):
        _c1_base_cameras = original

        def __init__(self, episode):
            self._lighting_settings = _kit_settings(None)
            if not probe:
                apply_capture_profile(profile, settings=self._lighting_settings)
            super().__init__(episode)
            self._lighting_logged = False
            if not probe:
                self._lighting_actual = apply_capture_profile(profile, settings=self._lighting_settings)

        def capture(self, folder, step, *, paused):
            folder = Path(folder)
            if self._lighting_logged:
                return super().capture(folder, step, paused=paused)

            comparisons = {}
            if probe:
                if not paused:
                    raise ValueError("The light probe requires paused replay capture")
                for label, exposure in (("collector_defaults", None), ("native_exposure", "native")):
                    if exposure is not None:
                        apply_capture_profile(exposure, settings=self._lighting_settings)
                    baseline = super().capture(folder / "lighting_probe" / label, step, paused=True)
                    comparisons[label] = {
                        "settings": _read_capture_settings(self._lighting_settings),
                        "cameras": frame_metrics(baseline),
                    }
                self._lighting_actual = apply_capture_profile(profile, settings=self._lighting_settings)
            paths = super().capture(folder, step, paused=paused)
            report = {
                "profile": profile,
                "step": step,
                "requested": requested,
                "settings": self._lighting_actual,
                "cameras": frame_metrics(paths),
            }
            if comparisons:
                report["comparisons"] = comparisons
            pending = folder / "lighting.json.tmp"
            pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
            pending.replace(folder / "lighting.json")
            self._lighting_logged = True
            print(
                "C1_PLACE_LIGHT " + json.dumps({
                    "profile": profile,
                    "mean_luma": {name: values["mean_luma"] for name, values in report["cameras"].items()},
                }),
                flush=True,
            )
            return paths

    collect.Cameras = CaptureCameras

