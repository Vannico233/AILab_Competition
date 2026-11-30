#!/usr/bin/env python3
"""Estimate a resting rectangular tray's major axis directly from raw depth."""

from time import monotonic

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PoseStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image

from depth_geometry import DEPTH_SCALE, camera_model, depth_rays, estimate_tray


WINDOW = 'Tray orientation | raw depth'


class TrayOrientation(Node):
    def __init__(self):
        super().__init__('tray_orientation')
        camera = self.declare_parameter('camera', '/camera/agentview').value.rstrip('/')
        depth_topic = self.declare_parameter('depth_topic', f'{camera}/depth/image_rect_raw').value
        info_topic = self.declare_parameter('info_topic', f'{camera}/depth/camera_info').value
        self.rois = [tuple(self.declare_parameter(name, [0, 0, 0, 0]).value)
                     for name in ('tray_roi', 'table_roi')]
        self.show = self.declare_parameter('show_image', True).value
        self.min_height = self.declare_parameter('min_height_m', 0.012).value
        self.max_height = self.declare_parameter('max_height_m', 0.20).value
        if not (0 < self.min_height < self.max_height):
            raise ValueError('Expected 0 < min_height_m < max_height_m')
        if any(len(roi) != 4 for roi in self.rois):
            raise ValueError('Each ROI must be [u, v, width, height]')
        if not self.show and any(roi[2] <= 0 or roi[3] <= 0 for roi in self.rois):
            raise ValueError('Provide tray_roi and table_roi for headless mode')
        self.bridge = CvBridge()
        self.publisher = self.create_publisher(PoseStamped, '~/pose', 10)
        self.last_frame = 0.0
        self.window_open = False
        self.sync = ApproximateTimeSynchronizer([
            Subscriber(self, Image, depth_topic, qos_profile=qos_profile_sensor_data),
            Subscriber(self, CameraInfo, info_topic, qos_profile=qos_profile_sensor_data),
        ], queue_size=8, slop=0.015)
        self.sync.registerCallback(self.on_frame)
        self.get_logger().info(f'Waiting for {depth_topic} and {info_topic}')

    def on_frame(self, message, info):
        now = monotonic()
        if now - self.last_frame < 0.1:
            return
        self.last_frame = now
        try:
            if (not message.header.frame_id or message.header.frame_id != info.header.frame_id
                    or (message.width, message.height) != (info.width, info.height)):
                raise ValueError('Raw depth and CameraInfo must describe the same frame and resolution')
            k, d = camera_model(info)
            if message.encoding not in DEPTH_SCALE:
                raise ValueError('Expected 16UC1 or 32FC1 depth')
            depth = self.bridge.imgmsg_to_cv2(message, 'passthrough').astype(np.float32)
            depth *= DEPTH_SCALE[message.encoding]
            if self.show:
                view = cv2.applyColorMap(np.uint8(np.clip(np.nan_to_num(depth), 0, 2) * 127), cv2.COLORMAP_TURBO)
                view[~np.isfinite(depth) | (depth <= 0)] = 0
                if not self.window_open:
                    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
                    self.window_open = True
                for i, subject in enumerate(('entire tray with a margin', 'a clear patch of table')):
                    if self.rois[i] == (0, 0, 0, 0):
                        self.get_logger().info(f'Select {subject} in depth image and press Enter')
                        self.rois[i] = cv2.selectROI(WINDOW, view, showCrosshair=True)
                        if self.rois[i][2] == 0:
                            self.get_logger().info('Selection cancelled. Closing orientation viewer.')
                            rclpy.try_shutdown()
                            return
                for (u, v, width, height), color in zip(self.rois, ((0, 230, 255), (80, 255, 80))):
                    cv2.rectangle(view, (u, v), (u + width - 1, v + height - 1), color, 1)
                cv2.imshow(WINDOW, view)
            for u, v, width, height in self.rois:
                if not (u >= 0 and v >= 0 and width > 0 and height > 0
                        and u + width <= message.width and v + height <= message.height):
                    raise ValueError('ROI lies outside the raw depth image')
            rays = depth_rays(message.width, message.height, tuple(k.ravel()), tuple(d))
            center, axes, ratio = estimate_tray(depth, rays, *self.rois, self.min_height, self.max_height)
            pose = PoseStamped(header=message.header)
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, center)
            q = pose.pose.orientation
            q.x, q.y, q.z, q.w = Rotation.from_matrix(axes).as_quat()
            self.publisher.publish(pose)
            if self.show:
                cv2.drawFrameAxes(view, k, d, Rotation.from_matrix(axes).as_rotvec(), center, 0.065)
                cv2.putText(view, f'Long / short: {ratio:.2f}', (12, 24), cv2.FONT_HERSHEY_SIMPLEX,
                            .55, (250, 250, 250), 1, cv2.LINE_AA)
                cv2.imshow(WINDOW, view)
        except (ValueError, cv2.error, CvBridgeError) as error:
            self.get_logger().warning(str(error), throttle_duration_sec=2)


def main():
    rclpy.init()
    node = None
    try:
        node = TrayOrientation()
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.04)
            if node.window_open and cv2.waitKey(1) == 27:
                break
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            if node.window_open:
                cv2.destroyAllWindows()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
