#!/usr/bin/env python3
"""Capture a RealSense RGB-D pair before and after SDK depth-to-color alignment."""

import argparse
from io import BytesIO
import json
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import pyrealsense2 as rs


def colorize(depth, scale, lo, hi):
    level = np.clip((depth * scale - lo) / (hi - lo), 0, 1)
    colored = cv2.applyColorMap(np.uint8(level * 255), cv2.COLORMAP_TURBO)
    colored[depth == 0] = 0
    return colored


def depth_edges(depth, scale):
    """Mark jumps between valid foreground and background depths."""
    z = depth.astype(np.float32) * scale
    edges = np.zeros(z.shape, dtype=bool)
    for before, after, marks in (
        (z[:, :-1], z[:, 1:], edges[:, 1:]),
        (z[:-1, :], z[1:, :], edges[1:, :]),
    ):
        marks |= (before > 0) & (after > 0) & (np.abs(before - after) > 0.05)
    return cv2.dilate(edges.astype(np.uint8), np.ones((2, 2), dtype=np.uint8)).astype(bool)


def labeled(image, title):
    band = np.full((36, image.shape[1], 3), 26, dtype=np.uint8)
    cv2.putText(band, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (245, 245, 245), 1, cv2.LINE_AA)
    return np.vstack((band, image))


def intrinsics(frame):
    p = frame.profile.as_video_stream_profile().get_intrinsics()
    return dict(width=p.width, height=p.height, fx=p.fx, fy=p.fy, cx=p.ppx, cy=p.ppy,
                model=str(p.model), coefficients=list(p.coeffs))


def timing(frame):
    return dict(frame_number=frame.get_frame_number(), timestamp_ms=frame.get_timestamp(),
                timestamp_domain=str(frame.get_frame_timestamp_domain()))


def capture(args):
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(args.serial)
    config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    profile = pipeline.start(config)
    device = profile.get_device()
    align = rs.align(rs.stream.color)
    try:
        for _ in range(args.warmup):
            pipeline.wait_for_frames()
        frames = pipeline.wait_for_frames()
        raw_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        aligned_frame = align.process(frames).get_depth_frame()
        raw = np.asanyarray(raw_frame.get_data()).copy()
        rgb = np.asanyarray(color_frame.get_data()).copy()
        aligned = np.asanyarray(aligned_frame.get_data()).copy()
        scale = raw_frame.get_units()
        ext = raw_frame.profile.get_extrinsics_to(color_frame.profile)
        info = dict(
            device=device.get_info(rs.camera_info.name), serial=args.serial,
            firmware=device.get_info(rs.camera_info.firmware_version), fps=args.fps,
            depth_scale_m=scale, color_timing=timing(color_frame), depth_timing=timing(raw_frame),
            color_intrinsics=intrinsics(color_frame), raw_depth_intrinsics=intrinsics(raw_frame),
            depth_to_color_rotation_column_major=list(ext.rotation), depth_to_color_translation_m=list(ext.translation),
            valid_raw_pct=100 * np.mean(raw > 0), valid_aligned_pct=100 * np.mean(aligned > 0),
        )
    finally:
        pipeline.stop()
    return rgb, raw, aligned, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial', required=True)
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--warmup', type=int, default=30)
    args = parser.parse_args()
    rgb, raw, aligned, info = capture(args)
    scale = info['depth_scale_m']
    valid = raw[raw > 0]
    lo, hi = np.percentile(valid, (5, 95)) * scale if valid.size else (0, 1)
    hi = max(hi, lo + 0.1)
    overlay = rgb.copy()
    overlay[depth_edges(aligned, scale)] = (250, 230, 10)
    preview = np.vstack((
        np.hstack((labeled(rgb, 'RGB'), labeled(overlay, 'RGB + aligned depth edges (cyan)'))),
        np.hstack((labeled(colorize(raw, scale, lo, hi), 'Raw depth (depth viewpoint)'),
                   labeled(colorize(aligned, scale, lo, hi), 'SDK aligned depth (RGB viewpoint)'))),
    ))
    info['depth_preview_range_m'] = [lo, hi]

    arrays = BytesIO()
    np.savez_compressed(arrays, bgr=rgb, raw_z16=raw, aligned_z16=aligned)
    ok, png = cv2.imencode('.png', preview)
    if not ok:
        raise RuntimeError('Could not encode alignment preview')
    with ZipFile(sys.stdout.buffer, 'w', compression=ZIP_DEFLATED) as output:
        output.writestr('alignment.png', png.tobytes())
        output.writestr('frames.npz', arrays.getvalue())
        output.writestr('camera.json', json.dumps(info, indent=2) + '\n')


if __name__ == '__main__':
    main()
