"""Experimental outside-surface interlock for the C1 simulator."""

import math
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation


OVERLAP_TOLERANCE_M = 1e-6


class SurfaceStop(RuntimeError):
    def __init__(self, phase, **evidence):
        super().__init__(phase)
        self.phase = phase
        self.evidence = evidence


class SurfaceGuard:
    def __init__(self, episode, inspection, task):
        self.e = episode
        self.inspection = inspection
        self.task = task
        self.max_overlap = 0.0
        self.checked_ticks = 0
        self.last_checked = None
        self.release_seen = False

    def geometry(self, hand=None):
        e = self.e
        inspection = self.inspection
        plate_from_world = np.linalg.inv(e.world(e.plate))
        cache = e.G.XformCache()
        result = []
        for index, path, center, radius, points, faces in inspection.meshes:
            link = inspection.shelf.links[index]
            if hand and not link.GetName().startswith(hand + '_'):
                continue
            world_from_link = np.asarray(cache.GetLocalToWorldTransform(link)).T
            result.append((path, center, radius, points, faces, plate_from_world @ world_from_link))
        return result

    def depth(self, meshes, displacement=None):
        inspection = self.inspection
        peak, responsible = 0.0, None
        for path, center, radius, points, faces, transform in meshes:
            if displacement is not None:
                transform = displacement @ transform
            rotation, position = transform[:3, :3], transform[:3, 3]
            midpoint = rotation @ center + position
            reach = abs(rotation) @ radius
            if np.any(midpoint + reach < inspection.plate_lo) or np.any(midpoint - reach > inspection.plate_hi):
                continue
            vertices = points @ rotation.T + position
            depth = max(inspection.side._mesh_hull_depth(vertices, faces, hull) for hull in inspection.hulls)
            if depth > peak:
                peak, responsible = float(depth), path
        return peak, responsible

    def record_tick(self):
        tick = int(self.e.tick)
        if tick == self.last_checked:
            return
        self.last_checked = tick
        self.checked_ticks += 1
        depth, mesh = self.depth(self.geometry())
        self.max_overlap = max(self.max_overlap, depth)
        if depth > OVERLAP_TOLERANCE_M:
            raise SurfaceStop('overlap_already_present', depth_m=depth, mesh=mesh)

    def block_overclose(self, action):
        e = self.e
        hand = action['hand']
        if not e.both(hand, e.plate):
            return
        name = f'{hand}_gripper_joint'
        prim = e.stage.GetPrimAtPath(f'/World/{e.actor}/joints/{name}')
        lower, upper = (math.radians(prim.GetAttribute(f'physics:{limit}Limit').Get())
                        for limit in ('lower', 'upper'))
        measured = float(e.dc.get_dof_position(e.dof(name)))
        requested = upper + action['opening'] * (lower - upper)
        if requested > measured + 1e-4:
            raise SurfaceStop('before_overclose', measured_rad=measured, requested_rad=requested,
                              measured_opening=(upper - measured) / (upper - lower))

    def check_move(self, hand, goal):
        e = self.e
        bed = '/World/Table/Nest/Seat/Bed'
        on_bed = self.task == 'place' and bool(self.inspection.side.contact_pairs(e, e.plate, bed))
        if e.both(hand, e.plate) and not self.release_seen and not on_bed:
            # A carried plate moves with the hand. Fixed-plate lookahead is
            # invalid here. Check the measured hand/plate pair on every tick.
            return
        plate_from_world = np.linalg.inv(e.world(e.plate))
        start, target = plate_from_world @ e.tcp(hand), plate_from_world @ goal
        displacement = target[:3, 3] - start[:3, 3]
        axis = Rotation.from_matrix(target[:3, :3] @ start[:3, :3].T).as_rotvec()
        meshes = self.geometry(hand)
        anchor = start[:3, 3]
        reach = max(np.linalg.norm((matrix[:3, :3] @ center + matrix[:3, 3]) - anchor)
                    + np.linalg.norm(radius) for _, center, radius, _, _, matrix in meshes)
        travel = np.linalg.norm(displacement) + reach * np.linalg.norm(axis)
        segments = max(1, math.ceil(travel / .00075))
        if segments > 2000:
            raise SurfaceStop('preview_out_of_range', predicted_travel_m=float(travel))
        for index in range(1, segments + 1):
            phase = index / segments
            rotation = Rotation.from_rotvec(phase * axis).as_matrix()
            frame = np.eye(4)
            frame[:3, :3] = rotation
            frame[:3, 3] = anchor + phase * displacement - rotation @ anchor
            depth, mesh = self.depth(meshes, frame)
            if depth > OVERLAP_TOLERANCE_M:
                raise SurfaceStop('before_predicted_sweep', preview_fraction=phase,
                                  predicted_depth_m=depth, mesh=mesh)

    def execute(self, action, delegate):
        e = self.e
        tick, approach = e.ticks, e.approach_door
        self.record_tick()

        def checked_ticks(count):
            for _ in range(count):
                tick(1)
                self.record_tick()

        def checked_approach(hand, goal, **kwargs):
            self.check_move(hand, goal)
            return approach(hand, goal, **kwargs)

        if action['op'] == 'set_gripper':
            self.block_overclose(action)
        with patch.object(e, 'ticks', checked_ticks), patch.object(e, 'approach_door', checked_approach):
            receipt = delegate.execute(action)
        if action['op'] == 'set_gripper' and action['opening'] >= .95 and self.task == 'place':
            self.release_seen = True
        return receipt

    def inward_target(self):
        """Generate an intentionally invalid left move toward the plate's interior."""
        e, inspection = self.e, self.inspection
        middle = (inspection.plate_lo + inspection.plate_hi) / 2
        nearest = None
        for path, _, _, points, _, matrix in self.geometry('left'):
            if '_finger_link/' not in path:
                continue
            vertices = points @ matrix[:3, :3].T + matrix[:3, 3]
            distances = np.linalg.norm(vertices - middle, axis=1)
            index = distances.argmin()
            if nearest is None or distances[index] < nearest[0]:
                nearest = (float(distances[index]), vertices[index])
        if nearest is None:
            raise RuntimeError('No visible left fingertip was found')
        goal = e.tcp('left').copy()
        goal[:3, 3] += e.world(e.plate)[:3, :3] @ (middle - nearest[1])
        return goal
