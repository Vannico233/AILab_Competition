from fridge_expert import (
    BaseRules,
    DoorControl,
    Episode,
    Expert as CommonExpert,
    HANDS,
    INSTRUCTIONS,
    Miss,
    PADDLE,
    SEAT,
    StationRules,
    TASKS,
    pose,
    start_scene,
    transform,
)
import math
import numpy as np
from scipy.spatial.transform import Rotation


class Expert(CommonExpert):
    def __init__(self, app, i, case, variant):
        self.active = False
        self.variant = variant
        self.actions = []
        self.phase = "Reset"
        self.frames = []
        self.labels = []
        self.times = []
        self.carry = False
        self.missed_ticks = 0
        self.pulling = False
        self.pushing = False
        self.contact_ticks = 0
        self.arc_start = None
        self.push_degrees = 0.0
        self.max_missed = 0
        self.wrist = HANDS[i]
        self.right_assisting = False
        self.right_gain = 0.0
        self.right_touch_ticks = 0
        self.first_touch_angle = None
        self.first_touch_tick = None
        self.max_contact_speed = 0.0
        self.unintended_door_contact = False
        self.anchor = None
        super(CommonExpert, self).__init__(app, 1000, 0.0, i, scene_path=start_scene(i, case))
        self.case = case
        self.base_rules = BaseRules(self)

    def ticks(self, n):
        if not self.active:
            return super(CommonExpert, self).ticks(n)
        while n:
            dt = min(1 if self.right_assisting else 3, n, 20 - (self.tick - self.start_tick) % 20)
            super(CommonExpert, self).ticks(dt)
            n -= dt
            if self.carry or self.pulling:
                held = self.both("left", self.plate) if self.carry else self.both("left", PADDLE)
                self.missed_ticks = 0 if held else self.missed_ticks + dt
                self.max_missed = max(self.max_missed, self.missed_ticks)
                if self.missed_ticks > 12:
                    raise Miss("Lost paired finger contact during transport or pull")
            if self.pushing:
                angle = self.angle("UpperDoor", "z")
                touch = self.door_touch("right")
                if touch:
                    self.contact_ticks += dt
                    if self.arc_start is None:
                        self.arc_start = angle
                    self.push_degrees = max(self.push_degrees, self.arc_start - angle)
                else:
                    self.arc_start = None
            if self.anchor is not None:
                (x, y, yaw) = self.base_rules._at()
                self.max_base_xy = max(self.max_base_xy, math.hypot(x - self.anchor[0], y - self.anchor[1]))
                self.max_base_yaw = max(
                    self.max_base_yaw, abs(math.degrees(math.remainder(yaw - self.anchor[2], 2 * math.pi)))
                )
                if self.max_base_xy > 0.025 or self.max_base_yaw > 2.5:
                    raise Miss("Base moved from its stationary opening pose")
            if self.right_assisting:
                angle = self.angle("UpperDoor", "z")
                for pair in self.contact:
                    if any(("/World/UpperDoor/" in p for p in pair)) and any(
                        ("/World/R1/" in p for p in pair)
                    ):
                        if not any(("/R1/right_gripper_" in p and "_finger_link/" in p for p in pair)):
                            self.unintended_door_contact = True
                if self.door_touch("right") and (not self.door_touch("left")):
                    if self.first_touch_angle is None:
                        self.first_touch_angle = angle
                        self.first_touch_tick = self.tick
                    self.right_touch_ticks += dt
                    self.right_gain += max(0.0, angle - self.last_angle)
                    self.max_contact_speed = max(self.max_contact_speed, (angle - self.last_angle) * 120 / dt)
                self.last_angle = angle
            if (self.tick - self.start_tick) % 20 == 0:
                self.snapshot()

    def open_door(self):
        self.mark("Base / park before interacting")
        self.base_rules.synchronize()
        from ready_pose import READY

        self.posture({f"{s}_arm_joint{k}": v for (s, qs) in READY.items() for (k, v) in enumerate(qs, 1)})
        self.posture({f"leg_joint{k}": 0.0 for k in range(1, 6)})
        self.grip("left", False)

        def goal(gap):
            return self.world("/World/UpperDoor") @ pose([-0.551 - gap, -0.0075, 0.07], [1, 0, 0], [0, -1, 0])

        self.mark("Left hand / approach and pinch the green paddle")
        try:
            self.move("left", goal(0.045), True)
        except Miss:
            self.approach_door("left", goal(0.045), tol=0.013)
        self.move("left", goal(0))
        if abs(self.angle("UpperDoor", "z")) > 6:
            raise Miss("Door moved before the left-hand grasp")
        self.grip("left", True, PADDLE)
        self.pulling = True
        self.mark("Left hand / pull with the base stationary")
        held = np.linalg.solve(self.world("/World/UpperDoor"), self.tcp("left"))
        start = self.angle("UpperDoor", "z")
        hinge = self.world("/World/UpperDoor")[:3, 3]
        target = [42, 43, 43, 46][self.variant % 4]
        for a in np.arange(start + 2.0, target + 2.0, 2.0):
            g = transform(hinge, Rotation.from_euler("z", a, degrees=True)) @ held
            self.move("left", g, True)
        angle = self.angle("UpperDoor", "z")
        if angle < 27 or angle > 72 or (not self.both("left", PADDLE)):
            raise Miss(f"Left-hand pull stopped at {angle:.1f} deg")
        self.pulling = False
        self.mark("Left hand / release and clear for right hand")
        self.grip("left", False)
        g = self.tcp("left").copy()
        g[:3, 3] -= 0.14 * g[:3, 0]
        self.move("left", g, True)
        if self.door_touch("left"):
            raise Miss("Left hand has not released the door")
        left_angle = angle
        self.wrist = "right"
        self.mark("Right hand / approach the inside lower edge")
        self.grip("right", True)

        def fingertip(deg, radial, side, height):
            leaf = transform(hinge, Rotation.from_euler("z", deg, degrees=True))
            p = (leaf @ np.array([-radial, side, height - hinge[2], 1.0]))[:3]
            return pose(p, [0, 0, 1], [-1, 0, 0])

        a = self.angle("UpperDoor", "z")
        radius = 0.3 if self.variant % 2 == 0 else 0.34
        self.move("right", fingertip(a, radius, 0.09, 0.745), True)
        self.approach_door("right", fingertip(a, radius, 0.075, 0.862), tol=0.012)
        resting = self.angle("UpperDoor", "z")
        self.ticks(72)
        before = self.angle("UpperDoor", "z")
        if abs(resting - before) > 0.35 or self.door_touch("left") or self.door_touch("right"):
            raise Miss("Door or hands moving before the isolated right-hand push")
        self.right_assisting = True
        self.last_angle = before
        self.mark("Right fingers / push the door past 90 degrees")
        for a in np.arange(before, 108.0, 1.8):
            self.approach_door("right", fingertip(a, radius, 0.026, 0.87), tol=0.016, rot_tol=0.18)
            self.ticks(6)
            if self.angle("UpperDoor", "z") >= 97:
                break
        self.right_assisting = False
        pushed = self.angle("UpperDoor", "z")
        contact_onset = self.first_touch_angle is not None and abs(self.first_touch_angle - before) < 1.5
        if (
            not contact_onset
            or self.unintended_door_contact
            or self.right_touch_ticks < 10
            or (self.max_contact_speed < 5.0)
            or (self.right_gain < 2.0)
            or (pushed - before < 30.0)
        ):
            raise Miss(
                f"Right-finger impulse not verified: self.first_touch_angle={self.first_touch_angle!r} before={before!r} self.unintended_door_contact={self.unintended_door_contact!r} self.right_touch_ticks={self.right_touch_ticks!r} self.right_gain={self.right_gain!r} self.max_contact_speed={self.max_contact_speed!r} pushed={pushed!r}"
            )
        self.mark("Right hand / withdraw below the door")
        g = self.tcp("right").copy()
        g[2, 3] -= 0.15
        self.approach_door("right", g, tol=0.018)
        self.ticks(120)
        angle = self.angle("UpperDoor", "z")
        if angle <= 90 or any((self.door_touch(h) for h in ("left", "right"))):
            raise Miss("Door did not remain clear and open")
        return dict(
            door_deg=angle,
            left_pull_deg=left_angle,
            right_start_deg=before,
            right_end_deg=pushed,
            right_finger_contact_ticks=self.right_touch_ticks,
            right_contact_gain_deg=self.right_gain,
            right_impulse_verified=True,
            right_contact_onset_deg=self.first_touch_angle,
            pre_push_drift_deg=abs(before - resting),
            right_contact_speed_deg_s=self.max_contact_speed,
            peak_base_xy_m=self.max_base_xy,
            peak_base_yaw_deg=self.max_base_yaw,
        )
