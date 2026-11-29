"""Full-light door opening with a measured deeper left-hand paddle grasp."""
import os
import sys

import numpy as np
import door_contact as expert


class DeepOpen(expert.Expert):
    def move(self, hand, goal, *args, **kwargs):
        if hand == "left" and self.phase == "Left hand / approach and pinch the green paddle":
            door = self.world("/World/UpperDoor")
            local = np.linalg.solve(door, goal)
            if np.allclose(local[:3, 3], [-0.551, -0.0075, 0.07], atol=1e-5):
                local[0, 3] += float(os.environ["R1_PADDLE_EXTRA_MM"]) / 1000
                goal = door @ local
        return super().move(hand, goal, *args, **kwargs)

    def grip(self, hand, close, part=None):
        if hand != "left" or not close or part != expert.PADDLE:
            return super().grip(hand, close, part)
        depth = float(os.environ["R1_PADDLE_EXTRA_MM"]) / 1000
        at_close = np.linalg.solve(self.world("/World/UpperDoor"), self.tcp(hand))[0, 3]
        before = -0.54881128  # Original run, nearest recorded frame to closure.
        if at_close - before < depth * 0.50:
            raise expert.Miss("Insufficient measured insertion")
        super().grip(hand, close, part)
        for _ in range(24):
            self.ticks(1)
            if not self.both(hand, part):
                raise expert.Miss("Left fingers did not sustain paired paddle contact")
        self.grasp_metrics = dict(
            target_extra_mm=depth * 1000,
            actual_extra_mm=(at_close - before) * 1000,
            door_frame_tcp_x_before_m=before,
            door_frame_tcp_x_at_close_m=at_close,
            verified_paired_ticks=24,
        )

    def open_door(self):
        return dict(super().open_door(), **self.grasp_metrics)
