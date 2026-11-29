"""Replay only the actual pre-command physics poses through the three C1 cameras."""

from contextlib import ExitStack
import json
from unittest.mock import patch

import numpy as np


CAMERAS = ('head', 'left_wrist', 'right_wrist')
PADDLE = '/World/UpperDoor/Handle/Paddle'
PREVIEW_FILES = ('arm_side.png', 'right_wrist_preview.png')


def write(path, data):
    temp = path.with_suffix(path.suffix + '.pending')
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf8')
    temp.replace(path)


def calibrate_head(episode):
    from env.env import ENV
    from pxr import Gf, UsdGeom

    rig = json.loads((ENV/'config/head_camera.json').read_bytes())
    path = episode.index['R1','head_link2'] + '/SftCamera'
    camera = UsdGeom.Camera.Get(episode.stage, path)
    if not camera:
        raise RuntimeError(f'Missing head camera {path}')
    matrix = np.asarray(rig['local_camera_to_head']).T
    UsdGeom.Xformable(camera).MakeMatrixXform().Set(Gf.Matrix4d(matrix.tolist()))
    camera.GetFocalLengthAttr().Set(rig['focal_length_mm'])
    camera.GetHorizontalApertureAttr().Set(36.)


def camera_paths(episode, overrides):
    return {name: overrides.get(name, episode.index['R1',link]+'/SftCamera')
            for name, link in zip(CAMERAS, ('head_link2','left_wrist_camera_link','right_wrist_camera_link'))}


def arm_previews(episode, output, right_path):
    """Render the same measured decision from a side camera and the actual wrist."""
    from PIL import Image
    from pxr import Gf, UsdGeom
    from c1_place_lighting import apply_capture_profile

    stage = episode.stage
    camera = UsdGeom.Camera.Define(stage, '/World/C1_Right_Arm_Inspection')
    eye = Gf.Vec3d(1.02,-.83,1.47)
    target = Gf.Vec3d(.18,-.43,1.07)
    look = Gf.Matrix4d().SetLookAt(eye,target,Gf.Vec3d(0.,0.,1.)).GetInverse()
    camera.AddTransformOp().Set(look)
    camera.CreateHorizontalApertureAttr(36.)
    camera.CreateVerticalApertureAttr(27.)
    camera.CreateFocalLengthAttr(20.)
    camera.CreateClippingRangeAttr((.025,100.))
    apply_capture_profile('place')
    dimensions = (1600,1200)
    rep = episode.rep
    for name,path in zip(PREVIEW_FILES,(str(camera.GetPath()),right_path)):
        sensor = rep.create.render_product(path,dimensions)
        rgb = rep.AnnotatorRegistry.get_annotator('rgb')
        rgb.attach([sensor.path])
        try:
            for _ in range(3):
                rep.orchestrator.step(delta_time=0,rt_subframes=10,pause_timeline=True)
            pixels = np.asarray(rgb.get_data())
            if pixels.shape!=(*dimensions[::-1],4) or pixels[::15,::15,:3].std()<9:
                raise RuntimeError(f'Invalid inspection image from {path}')
            Image.fromarray(pixels[:,:,:3]).save(output/name)
        finally:
            rgb.detach([sensor.path])
            sensor.destroy()


def points(episode):
    from itertools import product
    from pxr import Usd, UsdGeom

    stage = episode.stage
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default','render'])
    result = {}
    for name, path in (('paddle',PADDLE),('plate',episode.plate),('holder','/World/Table/Nest')):
        p = stage.GetPrimAtPath(path)
        if not p or UsdGeom.Imageable(p).ComputeVisibility() == 'invisible':
            continue
        box = cache.ComputeWorldBound(p)
        bounds = box.GetRange()
        lower, upper = np.asarray(bounds.GetMin()), np.asarray(bounds.GetMax())
        if bounds.IsEmpty() or np.max(upper-lower) <= 1e-7:
            continue
        local = np.array(list(product(*zip(lower, upper))))
        matrix = np.asarray(box.GetMatrix()).T
        result[name] = (local @ matrix[:3,:3].T + matrix[:3,3]).tolist()
    if 'paddle' in result and episode.angle('UpperDoor','z') > 25.:
        # Fixed cavity aperture, measured in the C1 fridge's calibrated world frame.
        result['fridge_opening'] = [[x,.030,z] for x in (-.1675,.1675) for z in (.900,1.305)]
    return result


class Recording:
    def __init__(self, episode):
        self.e = episode
        self.prims = [p for p in episode.stage.Traverse() if p.HasAPI(episode.P.RigidBodyAPI)]
        self.start = episode.tick
        self.frames = []
        self.rows = []
        self.landmarks = []

    def mark(self, action):
        e = self.e
        clock = int(e.tick - self.start)
        if self.rows and clock <= self.rows[-1]['tick']:
            raise ValueError('Expected an actual physical step between decisions')
        context = e.decision_context(action.get('hand','left'))
        state = {k:context[k] for k in ('proprio','base_xy_yaw')}
        self.rows.append({'tick':clock,'robot_state':state,'action':action})
        cache = e.G.XformCache()
        self.frames.append(np.stack([np.asarray(cache.GetLocalToWorldTransform(p)).T for p in self.prims]))
        self.landmarks.append(points(e))

    def render(self, output, root, overrides, *, preview_index=None):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdUtils
        from env.env import Cameras
        from c1_place_lighting import apply_capture_profile

        e = self.e
        paths = [p.GetPath() for p in self.prims]
        stage = Usd.Stage.Open(UsdUtils.FlattenLayerStack(e.stage))
        for path in paths:
            prim = stage.GetPrimAtPath(path)
            e.P.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
            xform = e.G.Xformable(prim)
            xform.MakeMatrixXform()
            xform.SetResetXformStack(True)
        replay = output/'camera_replay.usdc'
        if not stage.GetRootLayer().Export(str(replay)):
            raise OSError(replay)
        e.timeline.stop()
        e.app.update()
        if not e.ctx.open_stage(str(replay)):
            raise RuntimeError(f'Could not open {replay}')
        for _ in range(8):
            e.app.update()
        e.stage = stage = e.ctx.get_stage()
        layer = stage.GetRootLayer()
        attrs = [layer.GetAttributeAtPath(path.AppendProperty('xformOp:transform')) for path in paths]
        named = camera_paths(e, overrides)
        substitutions = {camera_paths(e, {})[name]: path for name,path in overrides.items()}
        create = e.rep.create
        render_product = create.render_product

        def mapped(path, *args, **kwargs):
            return render_product(substitutions.get(str(path),path), *args, **kwargs)

        def set_pose(frame):
            with Sdf.ChangeBlock():
                for attr, matrix in zip(attrs,frame):
                    attr.default = Gf.Matrix4d(matrix.T.tolist())

        apply_capture_profile('place')
        with ExitStack() as stack:
            with patch.object(create, 'render_product', mapped):
                cameras = Cameras(e)
            stack.callback(cameras.close)
            apply_capture_profile('place')
            results = []
            calibration = []
            for index, (row, frame, truth) in enumerate(zip(self.rows,self.frames,self.landmarks)):
                set_pose(frame)
                images = cameras.capture(output,index,paused=True)
                specs = {}
                for name,path in named.items():
                    camera = UsdGeom.Camera.Get(stage,path)
                    horizontal = float(camera.GetHorizontalApertureAttr().Get())
                    specs[name] = {'world_from_camera':e.world(path).tolist(),
                                   'width':384,'height':288,'focal_length':float(camera.GetFocalLengthAttr().Get()),
                                   'horizontal_aperture':horizontal,'vertical_aperture':horizontal*.75}
                results.append(dict(row,rgb=[path.relative_to(output).as_posix() for path in images]))
                calibration.append({'tick':row['tick'],'cameras':specs,'landmarks':truth})
                print('RECORDED_RGB',index,[str(path).rsplit('/',2)[-2] for path in images],flush=True)
            write(output/'private_ground_truth.json',calibration)
            np.savez_compressed(output/'decision_poses.npz', poses=self.frames, prims=list(map(str,paths)))
        if preview_index is not None:
            set_pose(self.frames[preview_index])
            arm_previews(e,output,named['right_wrist'])
        write(output/'raw_turns.json',results)
