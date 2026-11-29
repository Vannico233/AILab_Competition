"""Detect current-image cues and independently audit their geometric support.

Camera matrices map USD camera coordinates (+X right, +Y up, -Z forward) to
world coordinates. Truth points never enter the detector or the returned cue.
The metric gate is lateral error at the scene landmark's depth, not a depth
estimate. The model's grounding therefore reports only image coordinates.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_opening, find_objects, label
from scipy.spatial import ConvexHull, QhullError


CAMERA_KEYS = ('head', 'left_wrist', 'right_wrist')
VIEW_NAMES = {'head': 'Head view', 'left_wrist': 'Left wrist', 'right_wrist': 'Right wrist'}
LANDMARK_NAMES = {'paddle': 'green paddle', 'fridge_opening': 'fridge opening',
                  'plate': 'plate', 'holder': 'holder'}
# Measure distance outside the projected landmark footprint. Both limits are strict.
ERROR_LIMITS = {'paddle': (6.0, .025), 'fridge_opening': (8.0, .035),
                'plate': (6.0, .022), 'holder': (7.0, .022)}
PREFERENCES = {
    'open': (('paddle', 'head'), ('paddle', 'left_wrist'), ('paddle', 'right_wrist'),
             ('fridge_opening', 'head')),
    'pick': (('fridge_opening', 'head'), ('paddle', 'head'), ('plate', 'left_wrist')),
    'close': (('paddle', 'right_wrist'), ('paddle', 'head'), ('paddle', 'left_wrist'),
              ('fridge_opening', 'head')),
    'place': (('holder', 'right_wrist'), ('holder', 'left_wrist'), ('holder', 'head'),
              ('plate', 'left_wrist')),
}


class GroundingRejected(ValueError):
    """The frame has no independently verified grounding candidate."""

    def __init__(self, task, audit):
        super().__init__(f'No visible grounding passed for {task}: {audit}')
        self.audit = audit


@dataclass(frozen=True)
class Candidate:
    landmark: str
    view: str
    pixel: tuple


def read_images(rgb):
    if isinstance(rgb, Mapping):
        if set(rgb) != set(CAMERA_KEYS):
            raise ValueError('Expected head and both wrist images')
        sources = [rgb[key] for key in CAMERA_KEYS]
    else:
        sources = list(rgb)
        if len(sources) != len(CAMERA_KEYS):
            raise ValueError('Expected head and both wrist images')
    images = {}
    for key, item in zip(CAMERA_KEYS, sources):
        if isinstance(item, np.ndarray):
            pixels = item
        else:
            with Image.open(item) as image:
                pixels = np.asarray(image.convert('RGB'))
        if pixels.shape != (288, 384, 3) or pixels.dtype != np.uint8:
            raise ValueError(f'Expected a 384x288 RGB image for {key}')
        images[key] = pixels.astype(np.int16)
    return images


def crop_mask(mask, extent):
    left, top, right, bottom = extent
    result = np.zeros_like(mask)
    result[top:bottom, left:right] = mask[top:bottom, left:right]
    return result


def components(mask):
    labeled, _ = label(mask)
    for i, box in enumerate(find_objects(labeled), 1):
        if box is None:
            continue
        local = labeled[box] == i
        area = int(local.sum())
        ys, xs = np.nonzero(local)
        pixels = np.column_stack((xs + box[1].start, ys + box[0].start))
        # Anchor to a real supported pixel even when the component has a hole.
        center = pixels[np.argmin(np.sum((pixels - pixels.mean(axis=0)) ** 2, axis=1))]
        yield area, box, local, pixels, tuple(map(int, center))


def paddle(pixels, task, view):
    r, g, b = np.moveaxis(pixels, -1, 0)
    chroma = g - np.maximum(r, b)
    mask = (g >= 91) & (chroma >= 44)
    if view == 'head':
        # Fixed onboard head view. Restrict detection to the working zone and
        # exclude the green room plant at its far left.
        zone = (104, 86, 374, 280) if task == 'open' else (109, 74, 374, 278)
        mask = crop_mask(mask, zone)
    candidates = []
    for area, box, local, coords, center in components(mask):
        height, width = local.shape
        if area < 24 or area > 9000 or min(height, width) < 2:
            continue
        density = area / (height * width)
        if density < .32:
            continue
        score = np.sqrt(area) * density * chroma[coords[:, 1], coords[:, 0]].mean()
        candidates.append((score, center))
    return max(candidates)[1] if candidates else None


def fridge_opening(pixels, task, view):
    del view  # This detector deliberately uses only the calibrated head view.
    zone = (162, 87, 295, 198) if task == 'close' else (128, 81, 264, 196)
    lightness = pixels.mean(axis=-1)
    saturation = np.ptp(pixels, axis=-1)
    mask = crop_mask((lightness < 117) & (saturation < 43), zone)
    candidates = []
    for area, box, local, coords, center in components(binary_opening(mask)):
        height, width = local.shape
        if not 75 <= area <= 5200 or min(width, height) < 7 or max(width, height) > 5*min(width, height):
            continue
        density = area / (height * width)
        if density < .24:
            continue
        y, x = box
        top = lightness[max(0, y.start - 9):y.start, x]
        surround = float(top.mean()) if top.size else 0.
        score = np.sqrt(area) * (1.0 + density) * (1.0 + max(0., surround - 90.) / 140.)
        candidates.append((score, center))
    return max(candidates)[1] if candidates else None


def holder(pixels, task, view):
    del task
    r, g, b = np.moveaxis(pixels, -1, 0)
    zones = {'head': (120, 216, 289, 288),
             'left_wrist': (43, 85, 326, 288),
             'right_wrist': (150, 95, 294, 214)}
    mask = crop_mask((b - r >= 7) & (g - r >= 3) & (b <= 143) & (g <= 130), zones[view])
    candidates = []
    for area, box, local, coords, center in components(mask):
        height, width = local.shape
        if area < 35 or area > 9000 or min(height, width) < 4:
            continue
        density = area / (height * width)
        if density < .27:
            continue
        expanded = np.zeros_like(mask)
        expanded[box] = local
        surrounding = binary_dilation(expanded, iterations=7) & ~expanded
        white = np.mean(np.all(pixels[surrounding] >= 169, axis=-1)) if surrounding.any() else 0.
        score = np.sqrt(area) * density * (1.0 + white)
        candidates.append((score, center))
    return max(candidates)[1] if candidates else None


def plate(pixels, task, view):
    del view
    # Find neutral bright plate faces in the moving left-wrist camera. The
    # distinct dark cabinet and work holder offer preferred cues where present.
    zone = (119, 103, 253, 208) if task == 'pick' else (105, 78, 274, 215)
    brightness = pixels.mean(axis=-1)
    mask = crop_mask((brightness >= 181) & (np.ptp(pixels, axis=-1) <= 28), zone)
    candidates = []
    for area, box, local, _, center in components(binary_opening(mask)):
        height, width = local.shape
        if 85 <= area <= 4700 and min(height, width) >= 6 and .32 <= area / (height * width):
            # Components clipped by the search window are likely white table or cabinet surfaces.
            y, x = box
            if (x.start, y.start, x.stop, y.stop) == zone:
                continue
            candidates.append((area, center))
    return max(candidates)[1] if candidates else None


DETECTORS = {'paddle': paddle, 'fridge_opening': fridge_opening, 'holder': holder, 'plate': plate}


def estimate(task, rgb):
    """Return at most one image-only hypothesis for each semantic view."""
    images = read_images(rgb)
    hypotheses = []
    for landmark, view in PREFERENCES[task]:
        pixel = DETECTORS[landmark](images[view], task, view)
        if pixel is not None:
            hypotheses.append(Candidate(landmark, view, pixel))
    return hypotheses


def camera_projection(points, camera):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    transform = np.asarray(camera['world_from_camera'], dtype=float)
    width, height = camera['width'], camera['height']
    focal = camera['focal_length']
    aperture = (camera['horizontal_aperture'], camera['vertical_aperture'])
    if (transform.shape != (4, 4) or not np.all(np.isfinite(transform))
            or (width, height) != (384, 288) or not np.isfinite([*aperture, focal]).all()
            or min(*aperture, focal) <= 0 or not np.all(np.isfinite(points))):
        raise ValueError('Invalid synchronized camera calibration or world coordinates')
    local = np.linalg.solve(transform, np.column_stack((points, np.ones(len(points)))).T).T
    visible = local[:, 2] < -.015
    depth = -local[visible, 2]
    fxy = focal * np.array([width, height]) / np.array(aperture)
    ij = (local[visible, :2] / depth[:, None] * fxy * np.array([1, -1])
          + np.array([(width - 1)/2, (height - 1)/2]))
    return ij, depth, fxy


def projected_support_error(pixel, support):
    """Vector from the closest point of the projected convex footprint."""
    support = np.unique(support, axis=0)
    if len(support) == 1:
        return pixel - support[0]
    if len(support) > 2:
        try:
            hull = ConvexHull(support)
        except QhullError:
            support = support[[0, -1]]
        else:
            if np.all(hull.equations[:, :2] @ pixel + hull.equations[:, 2] <= 1.e-8):
                return np.zeros(2)
            support = support[hull.vertices]
    end = np.roll(support, -1, axis=0)
    edges = end - support
    t = np.clip(np.sum((pixel - support) * edges, axis=1) / np.sum(edges**2, axis=1), 0., 1.)
    residuals = pixel - (support + edges * t[:, None])
    return residuals[np.argmin(np.sum(residuals**2, axis=1))]


def validate_grounding(task, rgb, cameras, landmarks):
    """Return a compact visual cue and a separate, private acceptance audit.

    Each landmark is a world XYZ point or a list of samples defining the
    projected footprint of the named geometry. Omit known-invisible landmarks
    (such as a fridge opening hidden by a closed door).
    """
    hypotheses = estimate(task, rgb)
    if not hypotheses:
        raise GroundingRejected(task, [{'reason': 'no_visual_candidate'}])
    audit = []
    for candidate in hypotheses:
        tag, view, pixel = candidate.landmark, candidate.view, candidate.pixel
        if tag not in landmarks or landmarks[tag] is None:
            audit.append({'landmark': tag, 'view': view, 'pixel': pixel, 'reason': 'unavailable_truth'})
            continue
        support, depths, fxy = camera_projection(landmarks[tag], cameras[view])
        if not len(support):
            audit.append({'landmark': tag, 'view': view, 'pixel': pixel, 'reason': 'behind_camera'})
            continue
        delta = projected_support_error(np.asarray(pixel), support)
        pixel_error = float(np.linalg.norm(delta))
        truth_depth = float(np.median(depths))
        metric_error = float(np.linalg.norm(delta / fxy) * truth_depth)
        limit_px, limit_m = ERROR_LIMITS[tag]
        item = {'landmark': tag, 'view': view, 'pixel': pixel,
                'nearest_truth_pixel': (np.asarray(pixel) - delta).tolist(), 'truth_depth_m': truth_depth,
                'error_px': pixel_error, 'lateral_error_m': metric_error,
                'threshold_px': limit_px, 'threshold_m': limit_m}
        if pixel_error < limit_px and metric_error < limit_m:
            audit.append(dict(item, accepted=True))
            text = f'{VIEW_NAMES[view]} shows the {LANDMARK_NAMES[tag]} near ({pixel[0]}, {pixel[1]}) px.'
            return text, audit
        audit.append(dict(item, accepted=False))
    raise GroundingRejected(task, audit)
