"""Short camera-relative motion cues from current RGB and measured robot pose.

The estimate uses the current three RGB views, camera calibration and measured
TCP pose. Simulator landmark geometry is reserved for the independent gate.
Image directions describe an approach to the visible landmark, without
asserting that approach is the next action or that the landmark is in contact.
"""

import math

import numpy as np

from grounding import (DETECTORS, ERROR_LIMITS, LANDMARK_NAMES, GroundingRejected,
                       camera_projection, projected_support_error, read_images)


MOTION_VIEWS = {
    'head': 'Head', 'left_wrist': 'Left-wrist', 'right_wrist': 'Right-wrist',
}
TASK_HAND = {'open': 'left', 'pick': 'left', 'close': 'right', 'place': 'left'}
MOTION_PREFERENCES = {
    'open': (('paddle', 'left_wrist'), ('paddle', 'head'), ('paddle', 'right_wrist'),
             ('fridge_opening', 'head')),
    'pick': (('plate', 'left_wrist'), ('fridge_opening', 'head'), ('paddle', 'head')),
    'close': (('paddle', 'right_wrist'), ('paddle', 'head'), ('paddle', 'left_wrist'),
              ('fridge_opening', 'head')),
    'place': (('holder', 'left_wrist'), ('holder', 'right_wrist'), ('holder', 'head'),
              ('plate', 'left_wrist')),
}
DIRECTION_DEADBAND_PX = 7.


def world_tcp(robot_state, hand, world_from_base):
    """Use the calibrated base frame only for the measured TCP position."""
    if world_from_base is None:
        return None
    frame = np.asarray(world_from_base, dtype=float)
    position = np.asarray(robot_state['proprio'][hand]['xyz'], dtype=float)
    base = np.asarray(robot_state['base_xy_yaw'], dtype=float)
    if frame.shape != (4, 4) or position.shape != (3,) or base.shape != (3,):
        raise ValueError('Invalid measured base or TCP state for motion grounding')
    yaw_delta = math.atan2(frame[1, 0], frame[0, 0]) - base[2]
    if (not np.isfinite(frame).all() or not np.isfinite(position).all() or not np.isfinite(base).all()
            or np.linalg.norm(frame[:2, 3] - base[:2]) > .003
            or abs(math.atan2(math.sin(yaw_delta), math.cos(yaw_delta))) > .003):
        raise ValueError('Motion grounding base calibration differs from measured robot state')
    return frame[:3, :3] @ position + frame[:3, 3]


def image_anchor(camera, tcp):
    """Use the projected TCP in frame; otherwise use the camera image centre."""
    width, height = camera['width'], camera['height']
    if tcp is not None:
        points, _, _ = camera_projection(tcp, camera)
        if len(points) and np.all(points[0] >= 0) and np.all(points[0] <= [width-1, height-1]):
            return points[0], 'projected_tcp'
    return np.array([(width-1)/2, (height-1)/2]), 'image_center'


def direction_components(displacement):
    threshold = max(DIRECTION_DEADBAND_PX, .25 * np.max(np.abs(displacement)))
    return np.where(np.abs(displacement) > threshold, np.sign(displacement), 0).astype(int)


def describe(hand, tag, view, pixel, anchor_type, direction):
    x, y = direction
    words = []
    if y:
        words.append('up' if y < 0 else 'down')
    if x:
        words.append('left' if x < 0 else 'right')
    movement = ' and '.join(words)
    target = 'green handle' if tag == 'paddle' else LANDMARK_NAMES[tag]
    anchor = f'{MOTION_VIEWS[view]} view shows the {target} near ({pixel[0]}, {pixel[1]}) px.'
    if anchor_type == 'image_center':
        if not movement:
            return f'{anchor} Aim near image center.'
        return f'{anchor} Aim {movement} from image center.'
    if not movement:
        return f'{anchor} The {hand} TCP is nearly aligned in this view.'
    return f'{anchor} To approach, move the {hand} TCP {movement} in this view.'


def estimate_motion(task, rgb, cameras, robot_state, world_from_base=None):
    """Produce RGB hypotheses and coarse motion directions without landmark truth."""
    images = read_images(rgb)
    tcp = world_tcp(robot_state, TASK_HAND[task], world_from_base)
    estimates = []
    for tag, view in MOTION_PREFERENCES[task]:
        pixel = DETECTORS[tag](images[view], task, view)
        if pixel is None:
            continue
        anchor, source = image_anchor(cameras[view], tcp)
        delta = np.asarray(pixel) - anchor
        estimates.append((tag, view, pixel, anchor, source, direction_components(delta)))
    return estimates


def validate_motion_grounding(task, rgb, cameras, landmarks, robot_state, world_from_base=None):
    """Validate feature position and the RGB-derived direction against truth."""
    hypotheses = estimate_motion(task, rgb, cameras, robot_state, world_from_base)
    if not hypotheses:
        raise GroundingRejected(task, [{'reason': 'no_visual_candidate'}])
    audit = []
    for tag, view, pixel, anchor, anchor_type, direction in hypotheses:
        item = {'landmark': tag, 'view': view, 'pixel': pixel,
                'anchor_type': anchor_type, 'anchor_pixel': anchor.tolist(),
                'image_direction_xy': direction.tolist()}
        if landmarks.get(tag) is None:
            audit.append(dict(item, reason='unavailable_truth'))
            continue
        support, depths, fxy = camera_projection(landmarks[tag], cameras[view])
        if not len(support):
            audit.append(dict(item, reason='behind_camera'))
            continue
        delta = projected_support_error(np.asarray(pixel), support)
        nearest = np.asarray(pixel) - delta
        px_error = float(np.linalg.norm(delta))
        lateral_error = float(np.linalg.norm(delta/fxy) * np.median(depths))
        limit_px, limit_m = ERROR_LIMITS[tag]
        true_delta = nearest - anchor
        if np.any(direction):
            moving = direction != 0
            direction_ok = bool(np.all(direction[moving] * true_delta[moving] > 0.))
        else:
            direction_ok = bool(np.max(np.abs(true_delta)) <= DIRECTION_DEADBAND_PX)
        accepted = px_error < limit_px and lateral_error < limit_m and direction_ok
        audit.append(dict(item, nearest_truth_pixel=nearest.tolist(), error_px=px_error,
                          lateral_error_m=lateral_error, threshold_px=limit_px, threshold_m=limit_m,
                          direction_matches_truth=direction_ok, accepted=bool(accepted)))
        if accepted:
            cue = describe(TASK_HAND[task], tag, view, pixel, anchor_type, direction)
            return cue, audit
    raise GroundingRejected(task, audit)
