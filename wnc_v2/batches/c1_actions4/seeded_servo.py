"""A joint-space servo for one public Cartesian arm goal in the fixed C1 rig."""

from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


HANDS = ('left', 'right')
JOINT_COUNT = 7
CONTROL_TICKS = 4


def joint_rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0., 0.], [s, c, 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]])


def distance(actual, goal):
    position = float(np.linalg.norm(actual[:3, 3] - goal[:3, 3]))
    rotation = float(Rotation.from_matrix(actual[:3, :3].T @ goal[:3, :3]).magnitude())
    return position, rotation


class SeededServo:
    """Fit against the measured articulation, then use live PhysX arm drives."""

    def __init__(self, episode, reference):
        self.e = episode
        self.paths = {hand: [f'/World/{episode.actor}/leg_link5', *(
            f'/World/{episode.actor}/{hand}_arm_link{i}' for i in range(1, JOINT_COUNT + 1))]
            for hand in HANDS}
        self.joints = {hand: tuple(episode.dof(f'{hand}_arm_joint{i}') for i in range(1, JOINT_COUNT + 1))
                       for hand in HANDS}
        self.limits = {hand: np.asarray([bounds for _, axis, bounds in episode.chains[hand]
                                        if axis is not None], dtype=float)
                       for hand in HANDS}
        self.angles = {}
        self.pose_seeds = {}

        path = Path(reference)
        timed = path/'timed_motion.npz'
        with np.load(timed if timed.is_file() else path/'motion.npz', allow_pickle=False) as trace:
            names, frames = trace['paths'].tolist(), trace['frames'].astype(float)
        if not len(frames) or not np.isfinite(frames).all():
            raise ValueError('Invalid recorded pose reference for the IK seed')

        for hand in HANDS:
            links = frames[:, [names.index(item) for item in self.paths[hand]]]
            local = np.linalg.solve(links[:, :-1], links[:, 1:])
            delta = np.linalg.solve(local[0][None], local)
            if np.max(abs(delta[:, :, :3, 2] - [0., 0., 1.])) > .002:
                raise ValueError(f'{hand} reference does not match the seven-link C1 rig')
            offsets = np.unwrap(np.arctan2(delta[:, :, 1, 0], delta[:, :, 0, 0]), axis=0)
            self.angles[hand] = self.read(hand) + offsets
            tip_offset = np.linalg.solve(episode.world(self.paths[hand][-1]), episode.tcp(hand))
            self.pose_seeds[hand] = links[:, -1] @ tip_offset

    def read(self, hand):
        return np.array([self.e.dc.get_dof_position(joint) for joint in self.joints[hand]], dtype=float)

    def kinematics(self, hand, angles):
        links = np.stack([self.e.world(path) for path in self.paths[hand]])
        local = np.linalg.solve(links[:-1], links[1:])
        tcp_offset = np.linalg.solve(links[-1], self.e.tcp(hand))

        def forward(q):
            parent = links[0]
            for transform, delta in zip(local, q - angles):
                parent = parent @ transform @ joint_rotation(delta)
            return parent @ tcp_offset

        return forward

    def solve(self, hand, goal, tol, rot_tol):
        """Return a bounded joint target fitted to the specified world TCP pose."""
        current = self.read(hand)
        forward = self.kinematics(hand, current)
        lo, hi = self.limits[hand].T
        low, high = lo + .0001, hi - .0001
        goal_rot = Rotation.from_matrix(goal[:3, :3]).inv()
        archive = self.pose_seeds[hand]
        xyz_error = np.linalg.norm(archive[:, :3, 3] - goal[:3, 3], axis=1)
        rot_error = (goal_rot * Rotation.from_matrix(archive[:, :3, :3])).magnitude()
        posture_error = np.linalg.norm(self.angles[hand] - current, axis=1)
        ranked = np.argsort(xyz_error + .18*rot_error + .012*posture_error)
        selected = []
        for index in ranked:
            q = self.angles[hand][index]
            if all(np.linalg.norm(q - other) > .20 for other in selected):
                selected.append(q)
                if len(selected) == 3:
                    break
        if distance(forward(current), goal)[0] < .05:
            guesses = [current, *selected]
        else:
            guesses = [*selected, current]

        best = None
        for guess in guesses:
            start = np.clip(guess, low, high)

            def residual(q):
                pose = forward(q)
                err = (goal_rot * Rotation.from_matrix(pose[:3, :3])).as_rotvec()
                return np.r_[pose[:3, 3] - goal[:3, 3], .20*err, .0008*(q - start)]

            fitted = least_squares(residual, start, bounds=(low, high), max_nfev=80)
            position, angle = distance(forward(fitted.x), goal)
            score = position/tol + angle/rot_tol
            if best is None or score < best[0]:
                best = (score, position, angle, fitted.x)
            if position <= .45*tol and angle <= .45*rot_tol:
                return fitted.x
        _, position, angle, target = best
        if position > .80*tol or angle > .80*rot_tol:
            raise RuntimeError(f'{hand} seeded IK residual {position:.4f} m, {angle:.4f} rad')
        return target

    def move(self, hand, goal, tol, rot_tol):
        """Move and settle one public target while leaving existing tick guards in force."""
        goal = np.asarray(goal, dtype=float)
        if (hand not in HANDS or goal.shape != (4, 4) or not np.isfinite(goal).all()
                or not np.isfinite([tol, rot_tol]).all() or min(tol, rot_tol) <= 0.):
            raise ValueError('Invalid Cartesian goal, active hand, or motion tolerance')
        e = self.e
        lo, hi = self.limits[hand].T
        previous_command = None
        for _ in range(4):
            q = self.read(hand)
            target = self.solve(hand, goal, tol, rot_tol)
            if previous_command is not None:
                # Preserve bounded drive preload when gravity or contact leaves a
                # persistent gap between the measured and commanded joint angles.
                lead = .70*np.clip(previous_command - q, -.075, .075)
                target = np.clip(target + lead, lo + .0001, hi - .0001)
            delta = target - q
            segments = max(1, int(np.ceil(1.5*np.max(abs(delta)) / .024)))
            for phase in np.linspace(0., 1., segments + 1)[1:]:
                factor = phase*phase*(3. - 2.*phase)
                for joint, angle in zip(self.joints[hand], q + factor*delta):
                    e.dc.set_dof_position_target(joint, float(angle))
                e.ticks(CONTROL_TICKS)
            previous_command = target
            settled = 0
            for _ in range(7):
                e.ticks(8)
                position, angle = distance(e.tcp(hand), goal)
                settled = settled + 1 if position <= tol and angle <= rot_tol else 0
                if settled >= 2:
                    return
        raise RuntimeError(f'{hand} seeded servo missed by {position:.4f} m, {angle:.4f} rad')
