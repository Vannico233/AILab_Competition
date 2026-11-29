"""Evaluate C1 Pick and Place with the tested outside-surface interlock."""

import argparse
from contextlib import ExitStack, redirect_stdout
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from unittest.mock import patch


RESPONSE = 'C1_RESPONSE '


def model_worker(base, h100, ascend):
    wire = sys.stdout
    with redirect_stdout(sys.stderr):
        import torch
        from peft import PeftModel
        from PIL import Image
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        processor = AutoProcessor.from_pretrained(base, local_files_only=True)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            base, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True)
        first, path = ('h100',h100) if h100 else ('ascend',ascend)
        model = PeftModel.from_pretrained(model, path, adapter_name=first)
        if h100 and ascend:
            model.load_adapter(ascend, adapter_name='ascend')
        model.to('cuda').eval()
        tokenizer = processor.tokenizer
        print(RESPONSE + json.dumps({'ready': True}), file=wire, flush=True)
        for line in sys.stdin:
            msg = json.loads(line)
            messages = msg['messages']
            model.set_adapter(msg['adapter'])
            images = []
            for block in messages[-1]['content']:
                if block['type'] == 'image':
                    with Image.open(block['image']) as image:
                        images.append(image.convert('RGB'))
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False)
            inputs = processor(text=[prompt], images=images, return_tensors='pt').to(model.device)
            with torch.inference_mode():
                result = model.generate(**inputs, do_sample=False, max_new_tokens=256,
                                        eos_token_id=tokenizer.eos_token_id, use_cache=True)
            text = tokenizer.decode(result[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
            print(RESPONSE + json.dumps({'text': text}), file=wire, flush=True)


def receive(worker):
    for line in worker.stdout:
        if line.startswith(RESPONSE):
            return json.loads(line.removeprefix(RESPONSE))
    raise RuntimeError(f'Inference worker exited before returning a response: {worker.poll()}')


def load_reader(data):
    name = 'c1_decision_input'
    spec = importlib.util.spec_from_file_location(name, data/'read_messages.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Dataset(data)


class SafetyStop(RuntimeError):
    pass


def live_policy(root, task, folder, e, side, overrides, expected, reader, generate):
    import numpy as np
    from carb import settings as carb_settings
    from pxr import UsdGeom

    print('C1_EVAL_POLICY',task,flush=True)
    from c1_place_lighting import apply_capture_profile
    from env.env import Cameras, ROLLOUT
    from env.controller.simulator_core import Miss
    from motion_grounding import describe, estimate_motion, TASK_HAND
    from recording import CAMERAS, camera_paths, calibrate_head, write
    from runner import LIMIT, Outcome, load_action_module
    from scale_variation import measure_reset
    from short_geometry import GeometryAudit
    from surface_guard import OVERLAP_TOLERANCE_M, SurfaceGuard, SurfaceStop

    print('C1_EVAL_CALIBRATE',task,flush=True)
    calibrate_head(e)
    measured = measure_reset(e, expected)
    write(folder/'reset.json', measured)
    api = load_action_module(root)
    executor = api.ActionInterface(e)
    audit = GeometryAudit(e, task, side)
    surface_guard = SurfaceGuard(e, audit, task)
    surface_stop = None
    audited = Outcome(e, task, side)
    if task == 'open':
        windows = expected['requested'].get('open_extra_settle_windows', 0)
        if type(windows) is not int or not 0 <= windows <= 5:
            raise ValueError('Invalid open-door settling budget')
        audited.open_extra_settle_windows = windows
    audit.capture()
    physics = e.ticks
    right_start = e.tcp('right')[:3, 3].copy()
    right_drift = 0.
    side_grasp = False

    def ticks(n):
        nonlocal right_drift, side_grasp
        for _ in range(n):
            start = e.tick
            angle = e.angle('UpperDoor', 'z') if task in ('open','close') else 0.
            try:
                physics(1)
            finally:
                # A physical guard can raise after advancing this tick.
                if e.tick != start:
                    audited.measure(angle)
                    audit.capture()
                    if task in ('open', 'pick', 'place'):
                        right_drift = max(right_drift, float(np.linalg.norm(e.tcp('right')[:3,3]-right_start)))
                    if task=='pick' and not side_grasp and e.both('left',e.plate):
                        side_grasp = bool(abs(e.world(e.plate)[:3,2] @ e.tcp('left')[:3,0]) < .35)
                    if (audit.shelf_intersections or audit.plate_overlap > 1e-6
                            or (task=='pick' and (audit.shelf_margin_failures or audit.shelf.contacts))):
                        raise SafetyStop('Observed unsafe shelf or plate geometry')

    named = camera_paths(e, overrides)
    settings = carb_settings.get_settings()
    play_simulations = '/app/player/playSimulations'

    def render_only(*, delta_time, rt_subframes, pause_timeline):
        if delta_time != 0 or pause_timeline:
            raise RuntimeError('Expected a render-only update of the active physics scene')
        enabled = settings.get(play_simulations)
        settings.set_bool(play_simulations, False)
        try:
            for _ in range(rt_subframes):
                e.app.update()
        finally:
            settings.set_bool(play_simulations, enabled if isinstance(enabled,bool) else True)

    apply_capture_profile('place')
    cameras = Cameras.__new__(Cameras)
    cameras.e, cameras.products = e, []
    for path in named.values():
        product = e.rep.create.render_product(path,tuple(ROLLOUT['image_size']))
        rgb = e.rep.AnnotatorRegistry.get_annotator('rgb')
        rgb.attach([product.path])
        cameras.products.append((product,rgb))
    rows, previous, feedback = [], None, None
    reason, detail, physical, terminal = 'step_limit', '', None, None
    track = [e.plate,'/World/UpperDoor',e.index[e.actor,'left_gripper_tcp_link'],
             e.index[e.actor,'right_gripper_tcp_link']]
    try:
        with patch.object(e, 'ticks', ticks), patch.object(e, 'record', lambda _:None):
            for step in range(LIMIT):
                state = e.decision_context(TASK_HAND[task])
                state = {key:state[key] for key in ('proprio','base_xy_yaw')}
                before = np.stack([e.world(path) for path in track])
                with patch.object(e.rep.orchestrator, 'step', render_only):
                    paths = cameras.capture(folder, step, paused=False)
                after = np.stack([e.world(path) for path in track])
                if not np.allclose(before,after,rtol=0.,atol=1.e-6):
                    raise RuntimeError('Rendering advanced the physical scene')
                print('C1_EVAL_OBSERVED',task,step+1,flush=True)
                specs = {}
                for name in CAMERAS:
                    path = named[name]
                    camera = UsdGeom.Camera.Get(e.stage,path)
                    horizontal = float(camera.GetHorizontalApertureAttr().Get())
                    specs[name] = {'world_from_camera':e.world(path).tolist(), 'width':384, 'height':288,
                                   'focal_length':float(camera.GetFocalLengthAttr().Get()),
                                   'horizontal_aperture':horizontal,'vertical_aperture':horizontal*.75}
                candidates = estimate_motion(task, paths, specs, state, e.link('base_link'))
                cue = None
                if candidates:
                    tag,view,pixel,_,mode,direction = candidates[0]
                    cue = describe(TASK_HAND[task],tag,view,pixel,mode,direction)
                obs = {'robot_state':state,'last_action':previous,'last_feedback':feedback,'grounding':cue,
                       'rgb':[p.relative_to(folder).as_posix() for p in paths]}
                response = generate(reader.input(task, folder, {'input': obs}))
                print('C1_EVAL_DECISION',task,step+1,flush=True)
                row = {'step':step+1, 'tick':int(e.tick), 'input':obs, 'response':response}
                rows.append(row)
                try:
                    action = api.validate(json.loads(response,object_pairs_hook=api.unique_object))
                except (ValueError, TypeError) as exc:
                    reason, detail = 'invalid_action', str(exc)
                    break
                row['action'] = action
                if task in ('open','pick','place') and action.get('hand') == 'right':
                    reason, detail = 'arm_schedule', 'Right arm is fixed for this task'
                    break
                try:
                    before = e.tick
                    audited.before_command(action)
                    receipt = surface_guard.execute(action, executor)
                    row['receipt'] = receipt
                    if not receipt['terminated'] and e.tick == before:
                        e.ticks(1)
                    audit.check_chunk()
                    if (audit.shelf_intersections or audit.plate_overlap > 1e-6
                            or (task=='pick' and (audit.shelf_margin_failures or audit.shelf.contacts))):
                        raise SafetyStop('Observed unsafe shelf or plate geometry')
                except SurfaceStop as exc:
                    surface_stop = {
                        'step': step + 1,
                        'phase': exc.phase,
                        'start_tick': int(before),
                        'end_tick': int(e.tick),
                        'evidence': exc.evidence,
                    }
                    row['receipt'] = {'terminated': True, 'status': 'safety_stop', 'phase': exc.phase}
                    row['surface_guard_stop'] = surface_stop
                    detail, reason = str(exc), 'safety_stop'
                    break
                except (Miss, RuntimeError) as exc:
                    detail = str(exc)
                    if isinstance(exc, SafetyStop) or any(word in detail.lower() for word in ('shelf clearance','shelf moved')):
                        reason = 'safety_stop'
                    elif 'support the plate' in detail:
                        reason = 'unsupported_release'
                    elif isinstance(exc, Miss) or type(exc).__name__=='Miss' or any(
                            word in detail.lower() for word in ('servo','gripper did not settle')):
                        reason = 'execution_failed'
                    else:
                        raise
                    break
                if receipt['terminated']:
                    terminal = receipt['status']
                    reason = 'done'
                    break
                previous, feedback = action, {'status':receipt['status']}
            if reason not in ('safety_stop','unsupported_release'):
                try:
                    physical = audited.finish()
                except SafetyStop as exc:
                    detail,reason = str(exc),'safety_stop'
                except RuntimeError as exc:
                    if not isinstance(exc, Miss) and type(exc).__name__!='Miss':
                        raise
                    if reason=='done':
                        detail,reason = str(exc),'execution_failed'
    finally:
        cameras.close()
    geometry = audit.finish()
    if (geometry['shelf_intersecting_ticks'] or geometry['plate_visual_mesh_overlap_m']>1e-6
            or (task=='pick' and (geometry['shelf_margin_violation_ticks'] or geometry['shelf_contact_ticks']))):
        detail,reason = 'Observed unsafe shelf or plate geometry','safety_stop'
    if physical is not None:
        checks = physical['checks']
        for stage in ('pulled_and_released','left_pushed','right_pushed'):
            checks.pop(stage,None)
        if task in ('open','pick','place'):
            checks['right_wrist_fixed'] = right_drift <= .02
        if task=='pick':
            checks['side_grasp'] = side_grasp
        physical['passed'] = all(checks.values())
    passed = bool(terminal=='success' and reason=='done' and physical and physical['passed'] and geometry['passed'])
    if reason=='done':
        reason = 'success' if passed else ('declared_failure' if terminal=='failure' else 'premature_done')
    measured_overlap = max(geometry['plate_visual_mesh_overlap_m'], surface_guard.max_overlap)
    if measured_overlap > OVERLAP_TOLERANCE_M:
        surface_outcome = 'actual_plate_overlap'
    elif surface_stop is None:
        surface_outcome = 'no_surface_stop'
    elif (surface_stop['phase'] in ('before_overclose', 'before_predicted_sweep')
          and surface_stop['start_tick'] == surface_stop['end_tick']):
        surface_outcome = 'blocked_before_motion'
    else:
        surface_outcome = 'other_surface_stop'
    result = {'passed':passed,'task':task,'reason':reason,'detail':detail,'steps':len(rows),
              'terminal':terminal,'physical':physical,'geometry':geometry,'reset':measured,
              'surface_guard':{'outcome':surface_outcome, 'stop':surface_stop,
                               'max_observed_overlap_m':measured_overlap,
                               'ticks_checked':surface_guard.checked_ticks}}
    write(folder/'decisions.json', rows)
    write(folder/'result.json', result)
    print('C1_EVAL_RESULT',folder.name,reason,len(rows),flush=True)
    print('C1_SURFACE_OUTCOME',surface_outcome,measured_overlap,flush=True)
    return result


def evaluate(root, reset, output, python, base, h100, ascend, *, only=None, dataset=None):
    frozen = root/'env/r1_runtime'
    for path in (root/'batches/c1_short_pilot',root/'batches/place_80_v4',root/'batches',
                 frozen,frozen/'env/controller',frozen/'experts/implementation',root/'batches/c1_actions4'):
        sys.path.insert(0,str(path))
    sys.argv = sys.argv[:1]
    app = None
    try:
        reader = load_reader(dataset if dataset is not None else root/'configs/policy')
        env = {**os.environ, 'HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','PYTHONUNBUFFERED':'1'}
        env.pop('PYTHONPATH',None)
        model_device = env.get('C1_MODEL_DEVICE')
        if model_device:
            env['CUDA_VISIBLE_DEVICES'] = model_device
        cmd = [str(python),'-u',str(Path(__file__).resolve()),'worker',str(base),
               '' if only=='ascend' else str(h100), '' if only=='h100' else str(ascend)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,encoding='utf8',env=env) as model:
            try:
                if receive(model) != {'ready':True}:
                    raise RuntimeError('Invalid inference worker handshake')
                print('C1_EVAL_MODEL_READY',only,flush=True)
                from isaacsim import SimulationApp

                app = SimulationApp({'headless':True,'renderer':'RayTracedLighting','multi_gpu':False,'active_gpu':0,
                                     'create_new_stage':False,'fast_shutdown':True})
                import runner
                import short_geometry
                from env.env import ENV

                fixtures = short_geometry.apply_fixture_layer

                def fixture_and_light(stage, root):
                    fixtures(stage, root)
                    layers = stage.GetRootLayer().subLayerPaths
                    lighting = str(ENV/'sim/full_light_setup.usda')
                    if lighting not in layers:
                        layers.insert(0,lighting)

                output.mkdir(parents=True,exist_ok=True)
                for label in ('h100','ascend') if only is None else (only,):
                    folder = output/label
                    if (folder/'result.json').is_file():
                        continue
                    if folder.exists():
                        index = len(list(output.glob(f'{label}.incomplete-*')))
                        folder.rename(output/f'{label}.incomplete-{index:03}')
                    folder.mkdir(exist_ok=False)

                    def generate(messages):
                        model.stdin.write(json.dumps({'adapter':label,'messages':messages})+'\n')
                        model.stdin.flush()
                        return receive(model)['text']

                    def policy(root, task, profile, case, reference, e, side, cameras=None, **kwargs):
                        try:
                            return live_policy(root,task,case,e,side,cameras or {},kwargs['reset'],reader,generate)
                        except BaseException:
                            (folder/'evaluator_error.txt').write_text(traceback.format_exc(),encoding='utf8')
                            traceback.print_exc()
                            raise

                    with ExitStack() as stack, patch.object(runner,'collect',policy), patch.object(
                            short_geometry,'apply_fixture_layer',fixture_and_light):
                        runner.open_stage(root,folder,reset['task'],reset['profile'],app,stack,reset=reset)
                    if not (folder/'result.json').is_file():
                        raise RuntimeError(f'No rollout result written for {folder}')
            finally:
                model.stdin.close()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        if app is not None:
            app.close()


def main():
    if len(sys.argv)>1 and sys.argv[1]=='worker':
        model_worker(*sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','cases','output','python','base','h100','ascend'):
        parser.add_argument(name,type=Path)
    parser.add_argument('index',type=int)
    parser.add_argument('--only',choices=('h100','ascend'))
    parser.add_argument('--dataset',type=Path,help='Use this dataset’s static policy prompt and task instructions.')
    args = parser.parse_args()
    cases = json.loads(args.cases.read_bytes())
    reset = cases[args.index]
    if reset['task'] not in ('pick', 'place'):
        parser.error('The surface-guard comparison uses Pick and Place resets')
    evaluate(args.root.resolve(strict=True),reset,args.output.resolve(),args.python,args.base,args.h100,args.ascend,
             only=args.only,dataset=args.dataset)


if __name__=='__main__':
    main()
