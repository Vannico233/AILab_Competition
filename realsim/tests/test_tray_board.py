import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from tray_pose import BOARD_IDS, TrayPose, estimate_board_pose, fit_board_pose


WIDTH, HEIGHT = 0.164, 0.078
POINTS = np.array([[-WIDTH / 2, -HEIGHT / 2, 0], [-WIDTH / 2, HEIGHT / 2, 0],
                   [WIDTH / 2, -HEIGHT / 2, 0], [WIDTH / 2, HEIGHT / 2, 0]])
K = np.array([[610., 0., 320.], [0., 605., 240.], [0., 0., 1.]])
D = np.array([0.07, -0.015, 0.001, -0.002, 0.0])


class TrayBoardTest(unittest.TestCase):
    def setUp(self):
        self.rotation = Rotation.from_euler('xyz', [162., 5., -23.], degrees=True)
        self.center = np.array([0.02, -0.08, 0.87])
        self.points = self.rotation.apply(POINTS) + self.center

    def test_recovers_signed_rotation_and_center_across_yaw(self):
        for yaw in (-30., -15., 0., 15., 30.):
            with self.subTest(yaw=yaw):
                expected = self.rotation * Rotation.from_euler('z', yaw, degrees=True)
                points = expected.apply(POINTS) + self.center
                center, axes = fit_board_pose(points, WIDTH, HEIGHT)
                np.testing.assert_allclose(center, self.center, atol=1e-9)
                self.assertLess((expected.inv() * Rotation.from_matrix(axes)).magnitude(), 1e-8)

    def test_rejects_swapped_id3_wrong_scale_and_bad_depth(self):
        self.assertIsNone(fit_board_pose(self.points[[0, 3, 2, 1]], WIDTH, HEIGHT))
        self.assertIsNone(fit_board_pose(self.points[[2, 3, 0, 1]], WIDTH, HEIGHT))
        self.assertIsNone(fit_board_pose(self.points, WIDTH * 1.6, HEIGHT))
        wrong_depth = self.points.copy()
        wrong_depth[3, 2] += 0.06
        self.assertIsNone(fit_board_pose(wrong_depth, WIDTH, HEIGHT))

    def test_rgb_projection_and_depth_sampling_with_lens_distortion(self):
        half = 0.023
        square = np.array([[-half, half, 0.], [half, half, 0.],
                           [half, -half, 0.], [-half, -half, 0.]])
        markers = cv2.projectPoints((POINTS[:, None] + square).reshape(-1, 3),
                                    self.rotation.as_rotvec(), self.center, K, D)[0].reshape(4, 4, 2)
        u, v = np.meshgrid(np.arange(640), np.arange(480))
        pixels = np.stack((u, v), axis=-1).reshape(-1, 1, 2).astype(np.float64)
        xy = cv2.undistortPoints(pixels, K, D).reshape(-1, 2)
        rays = np.column_stack((xy, np.ones(len(xy))))
        normal = self.rotation.as_matrix()[:, 2]
        depth = ((normal @ self.center) / (rays @ normal)).reshape(480, 640)
        center, axes = estimate_board_pose(markers, depth, 1.0, K, D, WIDTH, HEIGHT)
        np.testing.assert_allclose(center, self.center, atol=0.001)
        self.assertLess(np.degrees((self.rotation.inv() * Rotation.from_matrix(axes)).magnitude()), 0.5)

        center_id3 = cv2.projectPoints(POINTS[3:4], self.rotation.as_rotvec(), self.center, K, D)[0]
        x, y = np.rint(center_id3.ravel()).astype(int)
        depth[y - 2:y + 3, x - 2:x + 3] = np.nan
        self.assertIsNone(estimate_board_pose(markers, depth, 1.0, K, D, WIDTH, HEIGHT))

    def test_missing_or_duplicate_id_does_not_publish(self):
        class IncompleteBoard:
            show_image = False

            def detect_markers(self, image):
                return [None] * len(self.ids), np.array(self.ids)[:, None], []

        board = IncompleteBoard()
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        for ids in (BOARD_IDS[:3], (*BOARD_IDS, 3), (0, 1, 2, 4)):
            with self.subTest(ids=ids):
                board.ids = ids
                # Any attempt to estimate or publish with these detections raises.
                self.assertIs(TrayPose.track_board(board, image, (None, None, None, None, None)), image)
