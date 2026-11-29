"""Plan and measure a raised, upright view using R1's physical right wrist camera."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from seeded_servo import distance, joint_rotation


VIEWS = (
    ((.20,-.80,1.17),(-.10,-.32,.97),0.),
    ((.18,-.83,1.23),(-.10,-.27,1.01),0.),
    ((.34,-.63,1.44),(-.11,-.21,1.03),0.),
    ((.42,-.74,1.18),(.10,-.17,1.00),0.),
    ((.23,-.70,1.42),(-.14,-.29,1.04),-15.),
    ((.24633,-.67208,1.42637),(-.06892,-.35952,1.10167),-29.94),
    ((.24090,-.68870,1.42896),(-.09199,-.37585,1.10507),-23.67),
    ((.24034,-.68597,1.43392),(-.08869,-.35426,1.12521),-23.43),
    ((.4200686,-.0245150,1.2363671),(.2095879,.3064115,1.0157191),0.),
    ((-.1726556,-.1885385,1.1355312),(.0554524,.1969004,1.0919011),-36.43493),
)
SEEDS = (
    ((-2.6168,.2620,-.2759,2.3832,-1.0528,.4056,1.3949),
     (-2.7389,1.4822,1.4429,2.2057,1.2997,.7142,-1.3231)),
    ((-2.2598,.3107,-.9300,2.3645,-1.2428,.1455,1.5381),
     (-3.0030,1.6080,1.4354,2.2713,1.5768,.8226,-1.4851)),
    ((-2.3781,1.3245,2.8152,2.3659,1.7092,-.5979,-1.4324),
     (.3069,-1.0131,2.5365,-1.7745,-1.5359,-.1437,-1.5221)),
    ((-2.77063,1.43430,1.45754,2.18428,1.44108,.75230,-1.38605),
     (.59347,-.99282,-1.44687,1.62117,1.63232,.47312,-1.43290)),
    ((-1.54514,.43061,-2.86559,2.52241,-1.72910,-.68238,1.52447),
     (.64352,-1.39230,-.54742,2.18525,1.56859,-.63535,-1.44393)),
    ((-1.72813,.59346,-2.86697,2.51799,-1.74669,-.68539,1.48820),
     (.40673,-1.43405,-.57422,2.16105,1.73551,-.68504,-1.38533)),
    ((-1.64103,.51128,-2.88197,2.49986,-1.72011,-.70040,1.50036),
     (.54801,-1.38408,-.54096,2.14692,1.60865,-.70016,-1.47899)),
    ((-1.60182,.37802,-2.88197,2.50400,-1.81923,-.55518,1.49133),
     (.53474,-1.39145,-.53511,2.15607,1.68591,-.70067,-1.41617)),
    ((.23224,.65597,-.29081,1.09866,.99031,-.39880,-.57434),
     (.36352,1.02814,2.62159,-1.11291,-2.03257,-.09864,.64939)),
    ((.02896,1.47628,-.40137,1.22251,.66081,.47269,1.51177),)*2,
)
MAX_SHIFT_M = .015
MAX_TURN_RAD = .09
EXTENDED_VIEW_START = 8
EXTENDED_CLOSE_VIEWS = {8:((.0025885,-.0440074,1.2541955),(.0674564,.3941493,1.1747547),0.)}
CLOSE_CLEARANCE_JOINTS = {
    8: ((.31370,1.04137,2.63284,-1.42239,-2.02991,-.21237,1.03633),
        (.04112,1.12015,2.69676,-1.82868,-2.29925,-.53956,1.51820)),
    9: ((-.558969,1.591448,-.241332,1.954478,.132499,.045951,1.537831),),
}


def camera_pose(eye, target, roll_deg):
    eye, target = np.asarray(eye), np.asarray(target)
    z = eye-target
    z /= np.linalg.norm(z)
    x = np.cross([0,0,1],z)
    x /= np.linalg.norm(x)
    y = np.cross(z,x)
    result = np.eye(4)
    result[:3,:3] = np.column_stack((x,y,z)) @ Rotation.from_euler('z',roll_deg,degrees=True).as_matrix()
    result[:3,3] = eye
    return result


def arm_shape(frame, shoulder, elbow, wrist):
    """Measure upper- and lower-arm placement relative to the robot base."""
    frame = np.asarray(frame)[:3,:3]
    upper = frame.T @ (elbow-shoulder)
    forearm = frame.T @ (wrist-elbow)
    span = upper+forearm
    cosine = -float(upper @ forearm)/(np.linalg.norm(upper)*np.linalg.norm(forearm))
    return {'elbow_angle_deg':float(np.degrees(np.arccos(np.clip(cosine,-1,1)))),
            'elbow_forward_m':float(upper[0]),'elbow_right_m':float(-upper[1]),
            'elbow_below_shoulder_m':float(-upper[2]),'forearm_forward_m':float(forearm[0]),
            'forearm_left_m':float(forearm[1]),'wrist_above_elbow_m':float(forearm[2]),
            'wrist_forward_m':float(span[0]),'wrist_below_shoulder_m':float(-span[2])}


def enable_arm_contact_reports(scene):
    from pxr import PhysxSchema, Usd, UsdPhysics

    stage = Usd.Stage.Open(str(scene))
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/R1')):
        if prim.GetName().startswith(('right_arm_', 'right_gripper_')) and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
    if not stage.GetRootLayer().Save():
        raise OSError('Could not enable extended-arm contact measurements')


class RightObserver:
    def __init__(self, episode, task, view):
        self.e = episode
        self.task = task
        self.view = view
        self.path = episode.index[episode.actor,'right_wrist_camera_link']+'/SftCamera'
        spec = EXTENDED_CLOSE_VIEWS.get(view,VIEWS[view]) if task=='close' else VIEWS[view]
        self.goal = camera_pose(*spec)
        self.aim = np.asarray(spec[1])
        self.tcp_to_camera = np.linalg.solve(episode.tcp('right'),episode.world(self.path))
        self.tcp_goal = self.goal @ np.linalg.inv(self.tcp_to_camera)
        self.joints = [episode.dof(f'right_arm_joint{i}') for i in range(1,8)]
        self.links = [f'/World/{episode.actor}/leg_link5',
                      *(f'/World/{episode.actor}/right_arm_link{i}' for i in range(1,8))]
        self.low,self.high = np.asarray([lim for _,axis,lim in episode.chains['right'] if axis is not None]).T
        self.raised = None
        self.peak_shift = self.peak_turn = 0.

    def measured_fk(self):
        e = self.e
        q0 = np.array([e.dc.get_dof_position(j) for j in self.joints])
        links = np.stack([e.world(path) for path in self.links])
        offsets = np.linalg.solve(links[:-1],links[1:])
        wrist_to_tcp = np.linalg.solve(links[-1],e.tcp('right'))

        def forward(q):
            pose = links[0]
            for transform, delta in zip(offsets,q-q0):
                pose = pose @ transform @ joint_rotation(delta)
            return pose @ wrist_to_tcp

        return q0,forward

    def seed(self):
        q0,forward = self.measured_fk()
        target_rotation = Rotation.from_matrix(self.tcp_goal[:3,:3]).inv()
        preferred = np.asarray(SEEDS[self.view][int(self.task=='close')])

        def residual(q):
            pose = forward(q)
            turn = (target_rotation*Rotation.from_matrix(pose[:3,:3])).as_rotvec()
            return np.r_[pose[:3,3]-self.tcp_goal[:3,3],.19*turn,.001*(q-preferred)]

        rng = np.random.default_rng(54)
        best = None
        for start in (preferred,q0,*(q0+rng.normal(0.,.95,(12,7)))):
            solution = least_squares(residual,np.clip(start,self.low+.001,self.high-.001),
                                     bounds=(self.low+.0001,self.high-.0001),max_nfev=100)
            gap, turn = distance(forward(solution.x),self.tcp_goal)
            if gap < .002 and turn < .022:
                travel = float(np.linalg.norm(solution.x-preferred))
                if travel < .12:
                    return solution.x
                if best is None or travel < best[0]:
                    best = travel,solution.x
        if best is None:
            raise RuntimeError('Raised right wrist has no feasible calibrated arm pose')
        return best[1]

    def raise_arm(self, approach, goal):
        if not np.allclose(goal,self.tcp_goal,atol=1.e-6):
            raise ValueError('Right wrist lift requires the calibrated TCP target')
        print('RIGHT_WRIST_TARGET',self.view,goal[:3,3].round(4).tolist(),flush=True)
        return approach('right',goal,seed=self.seed(),tol=.004,rot_tol=.045)

    def initialize(self, approach):
        # Pick and Close begin from the raised articulation state. Only Open
        # records the lift from the low ready posture as a public action.
        e = self.e
        for joint, value in zip(self.joints,self.seed()):
            e.dc.set_dof_position(joint,float(value))
            e.dc.set_dof_position_target(joint,float(value))
        e.ticks(110)
        return approach('right',self.tcp_goal,tol=.004,rot_tol=.045)

    def capture(self):
        e = self.e
        camera = e.world(self.path).copy()
        shift,turn = distance(camera,self.goal)
        top = float(camera[2,3]-e.tcp('right')[2,3])
        toward = self.aim-camera[:3,3]
        alignment = float((-camera[:3,2]) @ (toward/np.linalg.norm(toward)))
        if shift > .011 or turn > .075 or top < .035 or camera[2,1] < .68 or alignment < .98:
            raise RuntimeError(f'Right wrist camera pose failed {shift:.4f} m/{turn:.3f} rad, '
                               f'height above TCP {top:.4f} m, forward alignment {alignment:.3f}')
        if self.fixture_contact():
            raise RuntimeError('Elevated right wrist contacts the refrigerator door')
        shape = arm_shape(e.link('base_link'),*(e.world(self.links[i])[:3,3] for i in (1,3,7)))
        self.raised = camera
        print('RIGHT_WRIST_READY',self.view,camera[:3,3].round(4).tolist(),round(top,4),flush=True)
        print('RIGHT_WRIST_SHAPE',shape,flush=True)
        return {'camera_path':self.path,'world_from_camera':camera.tolist(),'eye_z_above_tcp_m':top,
                'tcp_in_base':np.linalg.solve(e.link('base_link'),e.tcp('right')).tolist(),
                'right_q_rad':[float(e.dc.get_dof_position(j)) for j in self.joints],
                'alignment':alignment,'goal_error_m':shift,'goal_error_rad':turn,'arm_shape':shape}

    def fixture_contact(self):
        if self.view<EXTENDED_VIEW_START:
            return self.e.door_touch('right')
        return bool(self.fixture_contacts())

    def fixture_contacts(self):
        arm = (f'/World/{self.e.actor}/right_arm_',f'/World/{self.e.actor}/right_gripper_')
        fixture = ('/World/Fridge/', '/World/UpperDoor/', '/World/SampleBox/')
        return [pair for pair in self.e.contact
                if any(path.startswith(arm) for path in pair) and any(path.startswith(fixture) for path in pair)]

    def monitor(self):
        if self.task=='close':
            return
        if (self.raised is not None or self.view>=EXTENDED_VIEW_START) and self.fixture_contact():
            raise RuntimeError('The fixed right wrist obstructed the moving refrigerator door')
        if self.raised is None:
            return
        if self.e.tick % 4:
            return
        shift,turn = distance(self.e.world(self.path),self.raised)
        self.peak_shift = max(shift,self.peak_shift)
        self.peak_turn = max(turn,self.peak_turn)
        if shift > MAX_SHIFT_M or turn > MAX_TURN_RAD:
            raise RuntimeError(f'Fixed right wrist view drifted {shift:.4f} m / {turn:.3f} rad')

    def proof(self, initial):
        if initial is None:
            raise RuntimeError('Missing raised right wrist checkpoint')
        return {'passed':True,'view':self.view,'checkpoint':initial,
                'held_during_task':self.task in ('open','pick'),
                'max_shift_m':self.peak_shift,'max_turn_rad':self.peak_turn}
