"""Execute C1 waypoint rules through the public action interface and record current RGB."""

import argparse
from contextlib import ExitStack
import importlib.util
from itertools import chain
import json
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from recording import PADDLE, Recording, calibrate_head, write


TASKS = ('open','pick','close','place')
LIMIT = 15


def load_action_module(root):
    spec = importlib.util.spec_from_file_location('c1_action_interface',root/'env/actions.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def command(interface, episode, intent, first):
    op, *parameters = intent
    if op == 'done':
        return {'op':'done','status':'success'}
    hand, value = parameters
    if op == 'grip':
        return {'op':'set_gripper','hand':hand,'opening':round(float(value),7)}
    if op != 'move':
        raise ValueError(f'Unexpected waypoint intent {op}')
    if first:
        frame = 'head_camera'
        path = episode.index['R1','head_link2']+'/SftCamera'
        reference = episode.world(path) @ interface.OPTICAL_TO_USD
    else:
        frame = f'{hand}_tcp'
        reference = episode.tcp(hand)
    transform = np.linalg.solve(reference,np.asarray(value))
    terms = np.r_[transform[:3,3],Rotation.from_matrix(transform[:3,:3]).as_rotvec()]
    return {'op':'move_eepose','hand':hand,'frame':frame,
            'pose':dict(zip(interface.POSE_FIELDS,map(float,terms.round(8))))}


class Outcome:
    def __init__(self, e, task, side):
        self.e,self.task,self.side = e,task,side
        self.plate0 = e.world(e.plate)[:3,3].copy()
        self.held_during_close = True
        self.initial_right = e.tcp('right').copy()
        self.peak_open_deg = 0.
        self.contacts = 0
        self.contact_gain = 0.
        self.release_angle = None
        self.open_extra_settle_windows = 0

    def before_command(self, action):
        e = self.e
        if self.task == 'open' and action == {'op':'set_gripper','hand':'left','opening':1.0} and e.both('left',PADDLE):
            self.release_angle = float(e.angle('UpperDoor','z'))
        if (self.task=='place' and action['op']=='set_gripper' and action['hand']=='left'
                and action['opening']>=.95):
            if not self.side.contact_pairs(e,e.plate,'/World/Table/Nest/Seat/Bed'):
                raise RuntimeError('The holder must physically support the plate before release')
            # Release is now the commanded state, so the old transport monitor
            # must stop requiring paired holding contact while the jaws open.
            e.carry = False

    def measure(self, before):
        e = self.e
        if self.task in ('open','close'):
            angle = float(e.angle('UpperDoor','z'))
            self.peak_open_deg = max(self.peak_open_deg,angle)
            hand = 'left' if self.task=='open' else 'right'
            sign = 1. if self.task=='open' else -1.
            if e.door_touch(hand) and (self.task=='close' or self.release_angle is not None):
                self.contacts += 1
                self.contact_gain += max(0.,sign*(angle-before))
            if self.task=='close':
                self.held_during_close &= bool(e.both('left',e.plate))

    def finish(self):
        e = self.e
        task = self.task
        e.ticks(150 if task in ('open','close') else 72)
        if task in ('open','close'):
            first = float(e.angle('UpperDoor','z'))
            e.ticks(96)
            last = float(e.angle('UpperDoor','z'))
            if task=='open':
                for _ in range(self.open_extra_settle_windows):
                    if last > 90 and abs(last-first) <= 1:
                        break
                    first = last
                    e.ticks(96)
                    last = float(e.angle('UpperDoor','z'))
                checks = {'pulled_and_released':self.release_angle is not None and 35 <= self.release_angle <= 46,
                          'door_open':last>90 and abs(last-first)<=1,
                          'left_clear':not e.door_touch('left'),
                          'left_pushed':self.contacts>=8 and self.contact_gain>=12}
            else:
                checks = {'door_closed':abs(last)<4 and abs(last-first)<=1,
                          'plate_retained':self.held_during_close and bool(e.both('left',e.plate)),
                          'right_clear':not e.door_touch('right'), 'right_pushed':self.contacts>=8}
            detail = {'door_deg':last,'peak_open_deg':self.peak_open_deg,'contact_ticks':self.contacts,
                      'contact_gain_deg':self.contact_gain,'release_deg':self.release_angle}
        elif task=='pick':
            p=e.world(e.plate)[:3,3]
            detail={'plate_xyz_m':p.tolist(),'plate_lift_m':float(p[2]-self.plate0[2])}
            checks={'plate_withdrawn':bool(p[1]<-.08),'plate_lifted':bool(p[2]-self.plate0[2]>.035),
                    'left_holds_plate':bool(e.both('left',e.plate))}
        else:
            bed,alignment=self.side.holder_geometry(e)
            pre=e.world(e.plate)[:3,3].copy()
            e.ticks(72)
            plate=e.world(e.plate)
            p=plate[:3,3]
            yaw_axis=float(abs(alignment.as_matrix()[:,1] @ plate[:3,1]))
            detail={'plate_xyz_m':p.tolist(),'seat_xyz_m':bed.tolist(),
                    'seat_xy_error_m':float(np.linalg.norm(p[:2]-bed[:2])),
                    'settling_drift_m':float(np.linalg.norm(p-pre))}
            held=any(any(path.startswith(e.plate+'/') for path in pair) and
                     any('/R1/left_gripper_' in path for path in pair) for pair in e.contact)
            checks={'seated':detail['seat_xy_error_m']<=.0025 and abs(p[2]-bed[2])<=.0015 and yaw_axis>.998,
                    'bed_support':bool(self.side.contact_pairs(e,e.plate,'/World/Table/Nest/Seat/Bed')),
                    'settled':detail['settling_drift_m']<=.001,'released':not held}
        checks = {k:bool(v) for k,v in checks.items()}
        return {'checks':checks,**detail,'passed':all(checks.values())}


def collect(root, task, profile, case, reference, e, side, cameras=None, *, video=False,
            observer_view=None, reset=None):
    from short_geometry import GeometryAudit

    import door
    import pick_place

    calibrate_head(e)
    interface = load_action_module(root)
    execute = interface.ActionInterface(e)
    approach = e.approach_door
    observer = checkpoint = None
    entry_seed = None
    clearance_seed = None
    close_retract = []
    retracting = False
    unseeded_entry = observer_view is not None and task=='open' and profile==12
    if observer_view is not None:
        from right_observer import CLOSE_CLEARANCE_JOINTS, EXTENDED_VIEW_START, RightObserver

        observer = RightObserver(e,task,observer_view)
        if task=='open' and profile in (6,8,10,14):
            entry_seed = door.entry_seed(e)
            if profile==14:
                clearance_seed = door.entry_seed(e,clearance=True)
        if task!='open':
            if task=='close' and observer_view>=EXTENDED_VIEW_START:
                rest,forward = observer.measured_fk()
                for q in (*CLOSE_CLEARANCE_JOINTS.get(observer_view,()),rest):
                    seed = np.asarray(q)
                    close_retract.append((forward(seed),seed))
            with patch.object(e,'record',lambda _:None):
                observer.initialize(approach)
            checkpoint = observer.capture()
            if task=='close' and not e.both('left',e.plate):
                raise RuntimeError('Close initialization lost the left plate grasp')
    if reset is not None:
        from scale_variation import measure_reset

        reset_proof = measure_reset(e, reset)
        write(case/'scale_reset.json', reset_proof)
        if task=='open' and profile==14:
            entry_seed = door.entry_seed(e)
            clearance_seed = door.entry_seed(e,clearance=True)
    observation = Recording(e)
    motion = None
    if video:
        from record_video import Motion

        motion = Motion(observation, task)
        motion.sample()
    outcome = Outcome(e,task,side)
    if task == 'open' and reset is not None:
        windows = reset['requested'].get('open_extra_settle_windows', 0)
        if type(windows) is not int or not 0 <= windows <= 5:
            raise ValueError('Open reset must specify zero to five extra settle windows')
        outcome.open_extra_settle_windows = windows
    audit = GeometryAudit(e,task,side)
    audit.capture()
    tick = e.ticks
    tight = {'open':(.005,.10),'close':(.008,.12),'pick':(.003,.07),'place':(.0016,.045)}[task]
    seeded = None
    if task=='place' and profile>=2:
        from seeded_servo import SeededServo

        seeded = SeededServo(e,reference)

    def audited_ticks(count):
        for _ in range(count):
            before = e.angle('UpperDoor','z') if task in ('open','close') else 0.
            tick(1)
            outcome.measure(before)
            audit.capture()
            if observer is not None:
                observer.monitor()
                if retracting and observer.fixture_contact():
                    contacts = observer.fixture_contacts()
                    raise RuntimeError(f'Right arm contacted the fixture while leaving the observation pose: {contacts}')
            if motion is not None:
                motion.sample()
            if audit.shelf_intersections or (task=='pick' and (audit.shelf_margin_failures or audit.shelf.contacts)):
                raise RuntimeError('Shelf clearance failed during a recorded action')

    def precise_move(hand, goal, **_kwargs):
        nonlocal entry_seed, unseeded_entry, retracting
        tolerance, angular = tight
        if (observer is not None or reset is not None) and task=='open' and outcome.release_angle is not None:
            tolerance = .009
        if observer is not None and task=='open' and hand=='right' and observer.raised is None:
            return observer.raise_arm(approach,goal)
        if hand=='right' and close_retract:
            _,seed = close_retract.pop(0)
            retracting = True
            try:
                return approach(hand,goal,seed=seed,tol=tolerance,rot_tol=angular)
            finally:
                retracting = False
        if hand=='left' and entry_seed is not None:
            seed,entry_seed = entry_seed,None
            if clearance_seed is not None:
                approach(hand,door.entry_clearance(goal),seed=clearance_seed,tol=.009,rot_tol=.10)
            return approach(hand,goal,seed=seed,tol=.008,rot_tol=angular)
        if hand=='left' and unseeded_entry:
            unseeded_entry = False
            return approach(hand,goal,tol=.008,rot_tol=angular)
        if task=='open' and e.both(hand,PADDLE):
            tolerance, angular = .018, .23
        elif task=='open' and e.door_touch(hand):
            tolerance, angular = .014, .16
        elif task=='pick' and e.both(hand,e.plate):
            tolerance = .015
        if seeded is not None:
            bed = e.world('/World/Table/Nest/Seat/Bed')
            if profile==2 and goal[2,3] < bed[2,3]+.5*np.linalg.norm(bed[:3,2])+.042:
                tolerance, angular = .00055, .004
            return seeded.move(hand,goal,tolerance,angular)
        return approach(hand,goal,tol=tolerance,rot_tol=angular)

    steps = (door if task in ('open','close') else pick_place).plan(
        task,e,reference,profile,randomized=reset is not None)
    if observer is not None and task=='open':
        steps = chain((('move','right',observer.tcp_goal),),steps)
    if close_retract:
        steps = chain(tuple(('move','right',goal) for goal,_ in close_retract),steps)
    first = True
    finished = None
    with (case/'execution.jsonl').open('w',encoding='utf8') as log, patch.object(e,'ticks',audited_ticks), \
         patch.object(e,'approach_door',precise_move), patch.object(e,'record',lambda _:None):
        for intent in steps:
            if finished is not None or len(observation.rows)>=LIMIT:
                raise RuntimeError('The rule exceeded 15 decisions or continued after done')
            action = command(interface,e,intent,first)
            if action['op']=='move_eepose':
                first = False
            if action['op']=='done':
                finished = outcome.finish()
                if not finished['passed']:
                    write(case/'outcome_failed.json',finished)
                    raise RuntimeError(f'Physical task checks failed: {finished}')
            outcome.before_command(action)
            observation.mark(action)
            start = e.tick
            log.write(json.dumps({'step':len(observation.rows),'start_tick':start,'action':action})+'\n')
            log.flush()
            print('ACTION',task,len(observation.rows),json.dumps(action),flush=True)
            receipt = execute.execute(action)
            if observer is not None and task=='open' and checkpoint is None:
                checkpoint = observer.capture()
            observation.rows[-1]['receipt'] = receipt
            if not receipt['terminated'] and e.tick == start:
                e.ticks(1)
            print('ACTION_RESULT',task,len(observation.rows),receipt,flush=True)
    if finished is None:
        raise RuntimeError('Missing actual done')
    geometry = audit.finish()
    write(case/'geometry.json',geometry)
    if not geometry['passed']:
        raise RuntimeError(f'Physical geometry failed: {geometry}')
    proof = dict(finished,geometry=geometry,steps=len(observation.rows),task=task,profile=profile)
    if reset is not None:
        proof['scale_reset'] = reset_proof
    if observer is not None:
        proof['right_observer'] = observer.proof(checkpoint)
    write(case/'physical.json',proof)
    if motion is not None:
        motion.render(case,root,cameras or {})
    else:
        from right_observer import EXTENDED_VIEW_START

        preview = None
        if task=='open' and observer_view is not None and observer_view>=EXTENDED_VIEW_START:
            preview = 1
        observation.render(case,root,cameras or {},preview_index=preview)
        print('VERIFIED_PHYSICS_RGB',task,len(observation.rows),flush=True)


def open_stage(root, case, task, profile, app, stack, *, video=False, observer_view=None,
               reset=None):
    from env import variations
    from env.env import ENV, TASK_CONFIG, selected_episode
    from short_geometry import apply_fixture_layer, configure_stage
    from short_place import approved_module
    from pxr import Usd
    from scale_variation import expected_reset, shift_base, shift_holder, world_delta

    reference = root/'configs/reference'/task
    plan = json.loads((reference/'variation.json').read_bytes())
    source = root/'env/sim/AILAB_Competition_Assets/competition.usda'
    batch = approved_module(root)
    expected = None
    side = sys.modules[batch.SidePlace.__module__]
    stack.enter_context(patch.object(side,'MAX_VISUAL_OVERLAP_M',1.e-6))
    if task!='place':
        import c1_110_stage
        if task=='close':
            from short_close_grasp import calibrated_close_grasp
            stack.enter_context(calibrated_close_grasp(root))
        name = 'retrieve' if task=='pick' else task
        if reset is not None and task=='pick':
            x, y = reset['plate_offset_world_xy_m']
            plan['changes'].update(plate_x_m=x,plate_y_m=y,plate_yaw_deg=0.)
        scene = c1_110_stage.make_layer(ENV/'sim/stations'/f'{name}.usda',case,plan,variations.make_layer,source)
        configure_stage(scene,root)
        if reset is not None:
            stage = Usd.Stage.Open(str(scene))
            delta = shift_base(stage,reset)
            expected = expected_reset(stage,reset,delta)
            if not stage.GetRootLayer().Save():
                raise RuntimeError('Could not save randomized robot and brake reset')
            config = TASK_CONFIG[name]
            x, y, yaw = config['station_xy_m_yaw_deg']
            station = [x+float(delta[0]),y+float(delta[1]),yaw]
            stack.enter_context(patch.dict(TASK_CONFIG,{name:dict(config,station_xy_m_yaw_deg=station)}))
        if observer_view is not None:
            from right_observer import EXTENDED_VIEW_START, enable_arm_contact_reports

            if observer_view>=EXTENDED_VIEW_START:
                enable_arm_contact_reports(scene)
        return selected_episode(app,name,case,policy=lambda e:collect(
            root,task,profile,case,reference,e,side,video=video,observer_view=observer_view,
            reset=expected))

    from agent_loop.history import EpisodeHistory
    from env.controller.simulator_core import Miss, fk, pose, transform
    from experts import handoff
    from outside_wall_transfer import OutsideTransfer

    station_scene = ENV/'sim/stations/handoff.usda'
    if reset is not None:
        delta = world_delta(Usd.Stage.Open(str(station_scene)),reset)
        plan['changes'].update(robot_world_x_m=float(delta[0]),robot_world_y_m=float(delta[1]))
    scene = batch.make_layer(station_scene,case,plan,source)
    batch.calibrate_side_pinch(scene)
    stage = Usd.Stage.Open(str(scene))
    apply_fixture_layer(stage,root)
    if reset is not None:
        shift_holder(stage,reset)
        expected = expected_reset(stage,reset,delta)
    for face in ('Side0','Side1'):
        stage.GetPrimAtPath(f'/World/SampleBox/Colliders/{face}').GetAttribute('physxCollision:restOffset').Set(.00055)
    if not stage.GetRootLayer().Save():
        raise RuntimeError('Could not compose the latest Place scene')
    result = {'task':'place','group':plan['group'],'seed':plan['seed'],'slot':plan['slot']}

    def reset_and_run(e):
        expert = batch.BatchPlace(e,plan,result,Miss,pose,transform,EpisodeHistory,fk)
        with patch.object(e,'record',expert.record), patch.object(e,'snapshot',expert.snapshot):
            expert.start()
            left = batch.define_outer_cameras(e)[0]
            collect(root,task,profile,case,reference,e,side,
                    {'left_wrist':left,'right_wrist':expert.camera_path},video=video,reset=expected)

    with batch.calibrated_handoff(plan,result,OutsideTransfer,Miss):
        return handoff.run(app,list(TASK_CONFIG).index('handoff'),case,policy=reset_and_run)


def main():
    from right_observer import VIEWS

    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument('root',type=Path)
    options.add_argument('task',choices=TASKS)
    options.add_argument('profile',type=int)
    options.add_argument('case',type=Path)
    options.add_argument('--video',action='store_true')
    options.add_argument('--right-observer',type=int,choices=range(len(VIEWS)))
    options.add_argument('--reset-file',type=Path)
    args=options.parse_args()
    if args.task=='place' and args.right_observer is not None:
        options.error('The raised right wrist is only used at the refrigerator')
    reset = None
    if args.reset_file is not None:
        reset = json.loads(args.reset_file.read_bytes())
        if reset.get('task')!=args.task or reset.get('profile')!=args.profile or args.right_observer is not None:
            options.error('The sampled reset must match the task, profile and original right-arm schedule')
    root,case=args.root.resolve(strict=True),args.case.resolve()
    if root/'batches/c1_actions4/attempts' not in case.parents:
        raise ValueError('Expected an isolated attempt directory')
    case.mkdir(parents=True,exist_ok=False)
    frozen=root/'env/r1_runtime'
    for path in (root/'batches/c1_short_pilot',root/'batches/place_80_v4',root/'batches',
                 frozen,frozen/'env/controller',frozen/'experts/implementation'):
        sys.path.insert(0,str(path))
    print('START_ISAAC',args.task,args.profile,flush=True)
    sys.argv=sys.argv[:1]
    from isaacsim import SimulationApp

    app=SimulationApp({'headless':True,'renderer':'RayTracedLighting','multi_gpu':False,
                       'create_new_stage':False,'fast_shutdown':True})
    try:
        with ExitStack() as stack:
            open_stage(root,case,args.task,args.profile,app,stack,
                       video=args.video,observer_view=args.right_observer,reset=reset)
    except Exception as exc:
        traceback.print_exc()
        write(case/'failed.json',{'task':args.task,'profile':args.profile,'reason':str(exc)})
        raise
    finally:
        app.close()


if __name__=='__main__':
    main()
