"""CPU depth geometry usable from a Python pipeline or ROS 2 nodes."""

from functools import lru_cache

import cv2
import numpy as np


DEPTH_SCALE = {'16UC1': 0.001, '32FC1': 1.0}


def camera_model(info):
    k, d = np.asarray(info.k).reshape(3, 3), np.asarray(info.d, dtype=np.float64)
    if (not np.isfinite(k).all() or not np.isfinite(d).all() or k[0, 0] <= 0 or k[1, 1] <= 0
            or d.size not in (0, 4, 5, 8, 12, 14)
            or (np.any(d) and info.distortion_model not in ('plumb_bob', 'rational_polynomial'))):
        raise ValueError('Expected calibrated pinhole CameraInfo matching the input image')
    return k, d


@lru_cache(maxsize=4)
def depth_rays(width, height, intrinsics, distortion):
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    pixels = np.column_stack((u.ravel(), v.ravel())).astype(np.float32)
    k = np.asarray(intrinsics).reshape(3, 3)
    d = np.asarray(distortion)
    xy = cv2.undistortPoints(pixels.reshape(-1, 1, 2), k, d).reshape(-1, 2)
    return np.column_stack((xy, np.ones(xy.shape[0], dtype=np.float32)))


def reproject(depth_m, rays, rotation, translation, k_color, d_color, width, height):
    """Project calibrated depth rays into RGB and keep the closest Z at collisions."""
    z = depth_m.ravel()
    valid = np.isfinite(z) & (z > 0)
    xyz = rays[valid] * z[valid, None]
    output = np.full(width * height, np.inf, dtype=np.float32)
    if len(xyz):
        transform = np.column_stack((rotation, translation)).astype(np.float32)
        xyz = cv2.transform(xyz.reshape(-1, 1, 3), transform).reshape(-1, 3)
        xyz = xyz[np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)]
    if len(xyz):
        if np.any(d_color):
            zero = np.zeros(3)
            uv, _ = cv2.projectPoints(xyz, zero, zero, k_color, d_color)
            uv = uv.reshape(-1, 2)
        else:
            uv = xyz[:, :2] / xyz[:, 2, None]
            uv *= [k_color[0, 0], k_color[1, 1]]
            uv += [k_color[0, 2], k_color[1, 2]]
        uv = np.rint(uv)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
        u, v = uv[inside].astype(np.intp).T
        np.minimum.at(output, v * width + u, xyz[inside, 2])
    output[~np.isfinite(output)] = np.nan
    return output.reshape(height, width)


def support_plane(points):
    if len(points) < 100:
        raise ValueError('Select a clear table patch with more valid depth pixels')
    rng = np.random.default_rng(42)
    if len(points) > 1200:
        points = points[rng.choice(len(points), size=1200, replace=False)]
    best = np.empty(0, dtype=np.intp)
    for indices in rng.integers(len(points), size=(80, 3)):
        a, b, c = points[indices]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-6:
            continue
        distances = np.abs((points - a) @ (normal / length))
        inliers = np.flatnonzero(distances < 0.008)
        if len(inliers) > len(best):
            best = inliers
    if len(best) < 0.7 * len(points):
        raise ValueError('The table reference patch is not consistently planar')
    patch = points[best]
    origin = np.mean(patch, axis=0)
    _, singular_values, vh = np.linalg.svd(patch - origin, full_matrices=False)
    if singular_values[1] / np.sqrt(len(patch)) < 0.008:
        raise ValueError('Select a larger table patch with support in both image directions')
    normal = vh[-1]
    if normal @ origin > 0:
        normal = -normal  # +Z points out of the support surface toward the camera.
    return origin, normal


def crop(array, roi):
    u, v, width, height = roi
    return array[v:v + height, u:u + width]


def estimate_tray(depth_m, rays, tray_roi, table_roi, min_height=0.012, max_height=0.20):
    """Return footprint center, orientation (XYZ columns), and long/short axis ratio."""
    xyz = rays.reshape(*depth_m.shape, 3) * depth_m[:, :, None]
    table = crop(xyz, table_roi).reshape(-1, 3)
    origin, normal = support_plane(table[np.isfinite(table).all(axis=1) & (table[:, 2] > 0)])
    target = crop(xyz, tray_roi)
    above = (target - origin) @ normal
    foreground = (target[:, :, 2] > 0) & (above >= min_height) & (above <= max_height)
    closed = cv2.morphologyEx(foreground.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    if count <= 1:
        raise ValueError('No object above the table found in the tray region')
    index = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    x, y, width, height, _ = stats[index]
    if x == 0 or y == 0 or x + width == target.shape[1] or y + height == target.shape[0]:
        raise ValueError('The tray reaches the selection boundary; include the whole outline and a margin')
    points = target[(labels == index) & foreground]
    if len(points) < 100:
        raise ValueError('Too few valid points on the tray; check depth holes or the height threshold')

    reference = np.array([1., 0., 0.]) if abs(normal[0]) < 0.85 else np.array([0., 1., 0.])
    plane_x = reference - normal * (reference @ normal)
    plane_x /= np.linalg.norm(plane_x)
    plane_y = np.cross(normal, plane_x)
    basis = np.column_stack((plane_x, plane_y))
    planar = ((points - origin) @ basis).astype(np.float32)
    rectangle = cv2.minAreaRect(planar)
    short, long = sorted(rectangle[1])
    if short < 0.025 or long / short < 1.15:
        raise ValueError('Depth footprint is too small or too square for a reliable long axis')
    if cv2.contourArea(cv2.convexHull(planar)) < 0.65 * short * long:
        raise ValueError('Visible tray outline does not fit a rectangle')
    box = cv2.boxPoints(rectangle)
    sides = np.roll(box, -1, axis=0) - box
    direction = sides[np.argmax(np.linalg.norm(sides, axis=1))]
    if direction[0] < 0 or (direction[0] == 0 and direction[1] < 0):
        direction = -direction  # Pick one representative of the axis modulo 180 degrees.
    major = basis @ (direction / np.linalg.norm(direction))
    orientation = np.column_stack((major, np.cross(normal, major), normal))
    center = origin + basis @ np.array(rectangle[0])
    return center, orientation, long / short
