#!/usr/bin/env python3
from collections import deque
from time import monotonic

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PointStamped, PoseStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from tf2_geometry_msgs import do_transform_point, do_transform_pose_stamped
from tf2_ros import Buffer, TransformException, TransformListener


WINDOW = 'RGB-D tray pose'
DEPTH_SCALE = {'16UC1': 0.001, '32FC1': 1.0}
BOARD_IDS = (0, 1, 2, 3)  # Lower left, upper left, lower right, upper right.


def depth_at(depth, u, v, scale):
    """Sample axial depth in metres near a color pixel."""
    height, width = depth.shape
    if not (0 <= u < width and 0 <= v < height):
        return None
    patch = depth[max(v - 2, 0):v + 3, max(u - 2, 0):u + 3]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if valid.size < 3:
        return None
    near, median, far = np.percentile(valid, (10, 50, 90)) * scale
    if far - near > max(0.04, 0.03 * median):
        return None  # A window crossing a depth discontinuity cannot locate one surface.
    return float(median)


def fit_board_pose(points, width, height):
    """Fit a right-handed tray frame from the four ordered marker centers."""
    if not np.isfinite(points).all():
        return None
    lower_left, upper_left, lower_right, upper_right = points
    horizontal = np.array([lower_right - lower_left, upper_right - upper_left])
    vertical = np.array([upper_left - lower_left, upper_right - lower_right])
    edges = np.concatenate((np.linalg.norm(horizontal, axis=1), np.linalg.norm(vertical, axis=1)))
    expected = np.array([width, width, height, height])
    if np.any(np.abs(edges - expected) > 0.18 * expected):
        return None
    if np.linalg.norm(horizontal[0] - horizontal[1]) > 0.012:
        return None

    x_axis = horizontal.mean(axis=0)
    y_direction = vertical.mean(axis=0)
    x_length, y_length = np.linalg.norm([x_axis, y_direction], axis=1)
    if x_length < 1e-6 or y_length < 1e-6:
        return None
    x_axis /= x_length
    y_direction /= y_length
    if abs(x_axis @ y_direction) > 0.16:
        return None
    z_axis = np.cross(x_axis, y_direction)
    z_axis /= np.linalg.norm(z_axis)
    center = points.mean(axis=0)
    if z_axis @ center >= 0:
        return None
    rotation = np.column_stack((x_axis, np.cross(z_axis, x_axis), z_axis))
    return center, rotation


def estimate_board_pose(markers, depth, scale, k, d, width, height):
    """Recover tray pose from the perspective center and registered depth of each tag."""
    corners = np.asarray(markers, dtype=np.float64).reshape(4, 4, 2)
    normalized = cv2.undistortPoints(corners.reshape(-1, 1, 2), k, d).reshape(4, 4, 2)
    rays = np.concatenate((normalized, np.ones((4, 4, 1))), axis=2)
    centers = np.cross(np.cross(rays[:, 0], rays[:, 2]), np.cross(rays[:, 1], rays[:, 3]))
    if not np.isfinite(centers).all() or np.any(np.abs(centers[:, 2]) < 1e-10):
        return None
    center_rays = centers / centers[:, 2, None]
    zero = np.zeros(3)
    pixels = cv2.projectPoints(center_rays, zero, zero, k, d)[0].reshape(4, 2)
    if not np.isfinite(pixels).all():
        return None
    ranges = [depth_at(depth, u, v, scale) for u, v in np.rint(pixels).astype(int)]
    if any(value is None for value in ranges):
        return None
    return fit_board_pose(center_rays * np.array(ranges)[:, None], width, height)


class TrayPose(Node):
    def __init__(self, **node_options):
        super().__init__('tray_pose', **node_options)
        self.mode = self.declare_parameter('mode', 'click').value
        self.show_image = self.declare_parameter('show_image', True).value
        self.pixel = self.declare_parameter('pixel', [-1, -1]).value
        self.target_frame = self.declare_parameter('target_frame', '').value
        self.marker_id = self.declare_parameter('marker_id', 0).value
        marker_size = self.declare_parameter('marker_size_m', 0.06).value
        prefix = '/camera/agentview'
        rgb_topic = self.declare_parameter('rgb_topic', f'{prefix}/color/image_raw').value
        depth_topic = self.declare_parameter(
            'depth_topic', f'{prefix}/aligned_depth_to_color/image_raw'
        ).value
        info_topic = self.declare_parameter('info_topic', f'{prefix}/color/camera_info').value
        if self.mode not in ('click', 'aruco', 'aruco_board'):
            raise ValueError('mode must be click, aruco, or aruco_board')
        if len(self.pixel) != 2 or (min(self.pixel) < 0 and self.pixel != [-1, -1]):
            raise ValueError('pixel must be [u, v] or [-1, -1] for a mouse click')
        if self.mode == 'click' and not self.show_image and self.pixel == [-1, -1]:
            raise ValueError('Set pixel:="[u,v]" for headless click mode')

        self.bridge = CvBridge()
        self.window_open = False
        self.displayed_frame = None
        self.point_pub = self.create_publisher(PointStamped, '~/point', 10)
        self.pose_pub = None
        if self.mode != 'click':
            dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            has_aruco_detector = hasattr(cv2.aruco, 'ArucoDetector')
            parameters = (cv2.aruco.DetectorParameters() if has_aruco_detector
                          else cv2.aruco.DetectorParameters_create())
            parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            parameters.detectInvertedMarker = True
            if self.mode == 'aruco_board':
                parameters.errorCorrectionRate = 0.0
            if has_aruco_detector:
                self.detect_markers = cv2.aruco.ArucoDetector(dictionary, parameters).detectMarkers
            else:
                self.detect_markers = lambda image: cv2.aruco.detectMarkers(
                    image, dictionary, parameters=parameters
                )
            self.pose_pub = self.create_publisher(PoseStamped, '~/pose', 10)
        if self.mode == 'aruco':
            if not np.isfinite(marker_size) or marker_size <= 0 or not 0 <= self.marker_id < 50:
                raise ValueError('Use a positive marker_size_m and a DICT_4X4_50 ID from 0 to 49')
            half_side = marker_size / 2
            # Match the detector's corner order. The marker's +Y points up in its own plane.
            self.marker_corners = np.array([
                [-half_side, half_side, 0], [half_side, half_side, 0],
                [half_side, -half_side, 0], [-half_side, -half_side, 0],
            ], dtype=np.float64)
        if self.mode == 'aruco_board':
            self.board_width = self.declare_parameter('board_width_m', 0.164).value
            self.board_height = self.declare_parameter('board_height_m', 0.078).value
            dimensions = np.array([self.board_width, self.board_height])
            if not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
                raise ValueError('Board marker center spacings must be positive and finite')

        self.pending_tf = deque(maxlen=32)
        if self.target_frame:
            self.tf_buffer = Buffer(node=self)
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.target_point_pub = self.create_publisher(PointStamped, '~/point_in_target', 10)
            if self.pose_pub is not None:
                self.target_pose_pub = self.create_publisher(PoseStamped, '~/pose_in_target', 10)

        self.sync = ApproximateTimeSynchronizer([
            Subscriber(self, Image, rgb_topic, qos_profile=qos_profile_sensor_data),
            Subscriber(self, Image, depth_topic, qos_profile=qos_profile_sensor_data),
            Subscriber(self, CameraInfo, info_topic, qos_profile=qos_profile_sensor_data),
        ], queue_size=10, slop=0.025)
        self.sync.registerCallback(self.on_frame)
        self.get_logger().info(f'Waiting for {rgb_topic}, {depth_topic}, {info_topic}')
        if self.mode == 'click' and self.pixel == [-1, -1]:
            self.get_logger().info('Click a visible tray surface in the RGB window. Esc closes it.')

    def on_frame(self, rgb_msg, depth_msg, info):
        frame = rgb_msg.header.frame_id
        if (not frame or frame != info.header.frame_id or frame != depth_msg.header.frame_id
                or (rgb_msg.width, rgb_msg.height) != (info.width, info.height)
                or (depth_msg.width, depth_msg.height) != (info.width, info.height)):
            self.get_logger().warning('Expected depth aligned to RGB and matching RGB CameraInfo',
                                      throttle_duration_sec=3)
            return
        k = np.asarray(info.k).reshape(3, 3)
        d = np.asarray(info.d, dtype=np.float64)
        scale = DEPTH_SCALE.get(depth_msg.encoding)
        if (scale is None or not np.isfinite(k).all() or not np.isfinite(d).all()
                or k[0, 0] <= 0 or k[1, 1] <= 0 or d.size not in (0, 4, 5, 8, 12, 14)
                or (np.any(d) and info.distortion_model not in ('plumb_bob', 'rational_polynomial'))):
            self.get_logger().warning('Expected 16UC1 or 32FC1 depth and calibrated RGB intrinsics',
                                      throttle_duration_sec=3)
            return

        try:
            depth = self.bridge.imgmsg_to_cv2(depth_msg, 'passthrough')
            if self.show_image or self.mode != 'click':
                image = self.bridge.imgmsg_to_cv2(rgb_msg, 'bgr8')
            sample = (rgb_msg.header, depth, scale, k, d)
            if self.mode == 'aruco':
                image = self.track_marker(image, sample)
            elif self.mode == 'aruco_board':
                image = self.track_board(image, sample)
            elif self.pixel != [-1, -1]:
                self.publish_pixel(*self.pixel, sample)
        except (CvBridgeError, cv2.error) as error:
            self.get_logger().warning(f'Could not process RGB-D frame: {error}', throttle_duration_sec=3)
            return

        if self.show_image:
            if not self.window_open:
                cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
                if self.mode == 'click':
                    cv2.setMouseCallback(WINDOW, self.on_mouse)
                self.window_open = True
            self.displayed_frame = sample
            cv2.imshow(WINDOW, image)

    def on_mouse(self, event, u, v, _flags, _user_data):
        if event == cv2.EVENT_LBUTTONDOWN and self.displayed_frame is not None:
            self.publish_pixel(u, v, self.displayed_frame, log=True)

    def publish_pixel(self, u, v, sample, log=False):
        header, depth, scale, k, d = sample
        z = depth_at(depth, u, v, scale)
        if z is None:
            self.get_logger().warning(f'No valid depth near pixel ({u}, {v})', throttle_duration_sec=2)
            return
        pixel = np.array([[[u, v]]], dtype=np.float64)
        x, y = cv2.undistortPoints(pixel, k, d).ravel() * z
        self.publish_measurement(header, (x, y, z))
        if log:
            self.get_logger().info(f'({u}, {v}) -> ({x:.3f}, {y:.3f}, {z:.3f}) m in {header.frame_id}')

    def track_marker(self, image, sample):
        header, depth, scale, k, d = sample
        corners, ids, _ = self.detect_markers(image)
        if ids is None:
            return image
        matches = np.flatnonzero(ids.ravel() == self.marker_id)
        if matches.size != 1:
            return image
        marker = corners[matches[0]]
        pixels = marker.reshape(4, 2)
        found, rvec, tvec = cv2.solvePnP(self.marker_corners, pixels, k, d)
        if not found or not np.isfinite(tvec).all() or not np.isfinite(rvec).all() or tvec[2, 0] <= 0:
            return image
        projected, _ = cv2.projectPoints(self.marker_corners, rvec, tvec, k, d)
        if np.max(np.linalg.norm(projected.reshape(4, 2) - pixels, axis=1)) > 3:
            return image
        center, _ = cv2.projectPoints(np.zeros((1, 3)), rvec, tvec, k, d)
        u, v = np.rint(center.ravel()).astype(int)
        z = depth_at(depth, u, v, scale)
        pnp_z = tvec[2, 0]
        if z is None or abs(z - pnp_z) > max(0.05, 0.15 * pnp_z):
            self.get_logger().warning('Marker depth is missing or disagrees with PnP. Check marker size and alignment.',
                                      throttle_duration_sec=3)
            return image
        position = tvec.ravel() * (z / pnp_z)
        quaternion = Rotation.from_rotvec(rvec.ravel()).as_quat()
        self.publish_measurement(header, position, quaternion)
        if self.show_image:
            image = image.copy()
            cv2.aruco.drawDetectedMarkers(image, [marker], np.array([[self.marker_id]], dtype=np.int32))
            cv2.drawFrameAxes(image, k, d, rvec, position, float(self.marker_corners[1, 0]))
        return image

    def track_board(self, image, sample):
        header, depth, scale, k, d = sample
        corners, ids, _ = self.detect_markers(image)
        if ids is None:
            return image
        detections = {i: [] for i in BOARD_IDS}
        for marker_id, marker in zip(ids.ravel(), corners):
            if marker_id in detections:
                detections[marker_id].append(marker)
        if any(len(matches) != 1 for matches in detections.values()):
            if self.show_image:
                image = image.copy()
                cv2.aruco.drawDetectedMarkers(image, corners, ids)
                cv2.putText(image, 'Board needs one detection per ID (0-3)', (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1, cv2.LINE_AA)
            return image
        markers = [detections[i][0] for i in BOARD_IDS]
        pose = estimate_board_pose(markers, depth, scale, k, d, self.board_width, self.board_height)
        if pose is None:
            self.get_logger().warning('Rejected tray board: check marker layout and aligned depth.',
                                      throttle_duration_sec=3)
        else:
            center, axes = pose
            rotation = Rotation.from_matrix(axes)
            self.publish_measurement(header, center, rotation.as_quat())
        if self.show_image:
            image = image.copy()
            cv2.aruco.drawDetectedMarkers(image, markers, np.array(BOARD_IDS, dtype=np.int32)[:, None])
            if pose is not None:
                cv2.drawFrameAxes(image, k, d, rotation.as_rotvec(), center, self.board_height / 2)
            else:
                cv2.putText(image, 'Board geometry or depth rejected', (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1, cv2.LINE_AA)
        return image

    def publish_measurement(self, header, position, quaternion=None):
        point = PointStamped(header=header)
        point.point.x, point.point.y, point.point.z = map(float, position)
        self.point_pub.publish(point)
        pose = None
        if quaternion is not None:
            pose = PoseStamped(header=header)
            pose.pose.position = point.point
            orientation = pose.pose.orientation
            orientation.x, orientation.y, orientation.z, orientation.w = map(float, quaternion)
            self.pose_pub.publish(pose)
        if self.target_frame:
            self.pending_tf.append((monotonic() + 0.5, point, pose))

    def publish_transformed(self):
        while self.pending_tf:
            deadline, point, pose = self.pending_tf[0]
            try:
                transform = self.tf_buffer.lookup_transform(
                    self.target_frame, point.header.frame_id, Time.from_msg(point.header.stamp)
                )
            except TransformException as error:
                if monotonic() < deadline:
                    return  # Robot TF can arrive just after the matching image.
                self.pending_tf.popleft()
                self.get_logger().warning(f'Cannot transform to {self.target_frame}: {error}',
                                          throttle_duration_sec=3)
                continue

            self.pending_tf.popleft()
            target_point = do_transform_point(point, transform)
            target_point.header.stamp = point.header.stamp
            self.target_point_pub.publish(target_point)
            if pose is not None:
                target_pose = do_transform_pose_stamped(pose, transform)
                target_pose.header.stamp = pose.header.stamp
                self.target_pose_pub.publish(target_pose)


def main():
    rclpy.init()
    node = None
    try:
        node = TrayPose()
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.03)
            node.publish_transformed()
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
