"""Record simulated rigid-body motion and render a three-camera 3x review clip."""

from contextlib import ExitStack
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from recording import camera_paths, write


FPS = 30
PHYSICS_HZ = 120
SPEED = 3
TICK_STRIDE = PHYSICS_HZ * SPEED // FPS
SIZE = (1920, 1080)
MAIN_SIZE = (1280, 960)
INSET_SIZE = (576, 432)
VIEWS = {
    'open': ((-1.58, -1.39, 1.68), (.0, -.37, .93), 25., 'left_wrist', 'Open the refrigerator'),
    'pick': ((-1.56, -1.31, 1.66), (.0, -.35, .88), 24., 'left_wrist', 'Pick up the deep-well plate'),
    'close': ((1.02, -1.18, 1.68), (.10, -.24, .98), 23.5, 'right_wrist', 'Close the refrigerator'),
    'place': ((-2.05, -3.28, 1.72), (.15, -3.38, .84), 25., 'right_wrist', 'Place the plate on the holder'),
}


def encoder(root):
    if executable := shutil.which('ffmpeg'):
        return executable
    from imageio_ffmpeg import get_ffmpeg_exe

    return get_ffmpeg_exe()


def layout(title, wrist):
    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.new('RGB', SIZE, '#111a22')
    draw = ImageDraw.Draw(canvas)
    fonts = Path('/usr/share/fonts/truetype/dejavu')
    try:
        large = ImageFont.truetype(str(fonts/'DejaVuSans-Bold.ttf'),36)
        small = ImageFont.truetype(str(fonts/'DejaVuSans.ttf'),22)
    except OSError:
        large = ImageFont.load_default(size=36)
        small = ImageFont.load_default(size=22)
    draw.text((24,18),title,fill='#f2f7fb',font=large)
    draw.text((1585,26),'C1 SIMULATION  /  3×',fill='#b8d8e8',font=small)
    draw.text((24,64),'External camera',fill='#c0cbd5',font=small)
    draw.text((1320,64),'Head camera',fill='#c0cbd5',font=small)
    draw.text((1320,566),wrist,fill='#c0cbd5',font=small)
    return canvas


def package(output, video, metadata):
    parts = output/'video_transfer'
    parts.mkdir(exist_ok=True)
    chunks = []
    digest = hashlib.sha256()
    with video.open('rb') as stream:
        for index, data in enumerate(iter(lambda: stream.read(3 * 1024 * 1024), b'')):
            name = f'part{index:04}'
            (parts/name).write_bytes(data)
            digest.update(data)
            chunks.append([name,len(data),hashlib.sha256(data).hexdigest()])
    write(output/'video_ready.json',dict(metadata,chunks=chunks,sha256=digest.hexdigest()))


class Motion:
    def __init__(self, recording, task):
        self.e = recording.e
        self.prims = recording.prims
        self.start = recording.start
        self.task = task
        self.frames = []
        self.ticks = []

    def sample(self):
        tick = self.e.tick - self.start
        if tick % TICK_STRIDE:
            return
        cache = self.e.G.XformCache()
        self.frames.append(np.stack([np.asarray(cache.GetLocalToWorldTransform(p)).T for p in self.prims]))
        self.ticks.append(tick)

    def render(self, output, root, overrides):
        from pxr import Usd, UsdGeom, UsdUtils

        e = self.e
        paths = [p.GetPath() for p in self.prims]
        end_tick = e.tick-self.start
        if self.ticks != list(range(0,end_tick+1,TICK_STRIDE)):
            raise RuntimeError('The motion did not record a continuous physical tick sequence')
        np.savez_compressed(output/'video_motion.npz', poses=self.frames, ticks=self.ticks, prims=list(map(str,paths)))
        stage = Usd.Stage.Open(UsdUtils.FlattenLayerStack(e.stage))
        for path in paths:
            prim = stage.GetPrimAtPath(path)
            e.P.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
            xform = UsdGeom.Xformable(prim)
            xform.MakeMatrixXform()
            xform.SetResetXformStack(True)
        replay = output/'video_replay.usdc'
        if not stage.GetRootLayer().Export(str(replay)):
            raise OSError(replay)
        e.timeline.stop()
        e.app.update()
        self.render_stage(output,root,overrides,replay,paths,end_tick)

    def render_stage(self, output, root, overrides, replay, paths, end_tick):
        from PIL import Image
        from pxr import Gf, Sdf, UsdGeom
        from c1_place_lighting import apply_capture_profile

        e = self.e
        if not e.ctx.open_stage(str(replay)):
            raise RuntimeError(f'Could not open {replay}')
        for _ in range(8):
            e.app.update()
        e.stage = stage = e.ctx.get_stage()
        layer = stage.GetRootLayer()
        attrs = [layer.GetAttributeAtPath(path.AppendProperty('xformOp:transform')) for path in paths]
        if overrides is None:
            links = {'head_link2':'head','left_wrist_camera_link':'left_wrist','right_wrist_camera_link':'right_wrist'}
            named = {links[p.GetParent().GetName()]:str(p.GetPath())
                     for p in stage.Traverse() if p.GetName()=='SftCamera' and '/R1/' in str(p.GetPath())
                     and p.GetParent().GetName() in links}
        else:
            named = camera_paths(e,overrides)
        eye, target, focal, wrist, title = VIEWS[self.task]
        external = UsdGeom.Camera.Define(stage, '/World/C1_ReviewCamera')
        matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0.,0.,1.)).GetInverse()
        external.AddTransformOp().Set(matrix)
        external.CreateHorizontalApertureAttr(36.)
        external.CreateVerticalApertureAttr(27.)
        external.CreateFocalLengthAttr(focal)
        external.CreateClippingRangeAttr((.025,100.))
        wrist_label = 'Fixed right wrist camera' if self.task=='place' else f'{wrist.split("_")[0].title()} wrist camera'
        canvas = layout(title,wrist_label)
        binary = encoder(root)
        target_path = output/'task_3x.mp4'
        pending = output/'task_3x.pending.mp4'
        command = [binary,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080',
                   '-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','fast','-crf','16',
                   '-threads','5','-pix_fmt','yuv420p','-movflags','+faststart',str(pending)]
        apply_capture_profile('place')
        print('VIDEO_RENDER', self.task, len(self.frames), flush=True)
        with ExitStack() as stack:
            cameras = []
            specs = ((str(external.GetPath()),MAIN_SIZE,(24,92)),
                     (named['head'],INSET_SIZE,(1320,92)),(named[wrist],INSET_SIZE,(1320,597)))
            for path, size, corner in specs:
                product = e.rep.create.render_product(path, size)
                rgb = e.rep.AnnotatorRegistry.get_annotator('rgb')
                rgb.attach([product.path])
                stack.callback(product.destroy)
                stack.callback(rgb.detach,[product.path])
                cameras.append((rgb,size,corner))
            stream = subprocess.Popen(command,stdin=subprocess.PIPE)
            try:
                for index, matrices in enumerate(self.frames):
                    with Sdf.ChangeBlock():
                        for attr, pose in zip(attrs,matrices):
                            attr.default = Gf.Matrix4d(pose.T.tolist())
                    for attempt in range(3):
                        e.rep.orchestrator.step(delta_time=0,rt_subframes=6 if index==0 else 2,pause_timeline=True)
                        pixels = [np.asarray(rgb.get_data()) for rgb,_,_ in cameras]
                        if all(img.shape==(*size[::-1],4) for img,(_,size,_) in zip(pixels,cameras)):
                            main = pixels[0][::20,::20,:3]
                            if main.std()>8 and main.mean()>45:
                                break
                    else:
                        raise RuntimeError(f'Invalid RGB at video frame {index}')
                    for img, (_,_,corner) in zip(pixels,cameras):
                        canvas.paste(Image.fromarray(img[:,:,:3]),corner)
                    stream.stdin.write(canvas.tobytes())
                    if index%60==0 or index==len(self.frames)-1:
                        print('VIDEO_FRAME',index+1,len(self.frames),flush=True)
                stream.stdin.close()
                if stream.wait():
                    raise RuntimeError('The video encoder failed')
            finally:
                if stream.poll() is None:
                    stream.kill()
                    stream.wait()
        subprocess.run([binary,'-v','error','-xerror','-i',str(pending),'-f','null','-'],check=True)
        pending.replace(target_path)
        package(output,target_path,{'task':self.task,'size':SIZE,'fps':FPS,'speed':SPEED,
                                    'ticks':end_tick,'frames':len(self.frames)})
        print('VIDEO_READY',self.task,len(self.frames),flush=True)


def rerender(root, task, source, output):
    import json

    sys.path.insert(0,str(root/'batches/place_80_v4'))
    from isaacsim import SimulationApp

    proof = json.loads((source/'physical.json').read_bytes())
    if proof['task']!=task or not proof['passed'] or not proof['geometry']['passed']:
        raise ValueError('Only verified motion can be rendered again')
    output.mkdir(parents=True,exist_ok=False)
    for filename in ('physical.json','execution.jsonl'):
        shutil.copyfile(source/filename,output/filename)
    app = SimulationApp({'headless':True,'renderer':'RayTracedLighting','multi_gpu':False,
                         'create_new_stage':False,'fast_shutdown':True})
    try:
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Sdf

        e = SimpleNamespace(app=app,ctx=omni.usd.get_context(),rep=rep)
        motion = Motion(SimpleNamespace(e=e,prims=[],start=0),task)
        with np.load(source/'video_motion.npz',allow_pickle=False) as archive:
            motion.frames = archive['poses']
            paths = [Sdf.Path(p) for p in archive['prims'].tolist()]
        end_tick = int(json.loads((source/'video_ready.json').read_bytes())['ticks'])
        motion.render_stage(output,root,None,source/'video_replay.usdc',paths,end_tick)
    finally:
        app.close()


if __name__=='__main__':
    root, task, source, output = sys.argv[1:]
    sys.argv = sys.argv[:1]
    rerender(Path(root),task,Path(source),Path(output))
