"""Two idealized RGB-D cameras for the VLAI L1 RoboCasa workstation."""
from pathlib import Path
import xml.etree.ElementTree as ET
import hashlib, json
import numpy as np
from PIL import Image
import mujoco as mj

ROOT=Path(__file__).resolve().parents[1]
HEAD='fyp_femto_bolt_rgb'
DEPTH='fyp_femto_bolt_nfov'
WRIST='fyp_d405_wrist'
RGB=(1280,720)
def sha(x):
    return hashlib.sha256(x).hexdigest()

def write(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

from convert import add_rig
from layout import LEFT,PARK
def initialize(m,scene):
    d=mj.MjData(m)
    with np.load(scene/'init_state.npz') as init:
        d.qpos[18:]=init['qpos'][13:]
        d.qvel[18:]=init['qvel'][13:]
    d.qpos[:9]=LEFT+[.024,-.024]
    d.qpos[9:18]=PARK+[.038,-.038]
    d.ctrl[[7,15]]=[.024,.038]
    mj.mj_forward(m,d)
    return d

def flags():
    opt=mj.MjvOption()
    opt.geomgroup[:]=[0,1,1,0,0,0]
    opt.sitegroup[:]=0
    return opt

def focal(m,name,h):
    return float(h/(2*np.tan(np.deg2rad(m.cam_fovy[m.camera(name).id])*.5)))

def capture(m,d,run,channel):
    out=run/channel
    out.mkdir()
    w,h=RGB
    head=channel=='head'
    name=HEAD if head else WRIST
    dc=DEPTH if head else WRIST
    lo,hi=(.50,3.86) if head else (.07,.50)
    dw,dh=(640,576) if head else (w,h)
    mj.mj_forward(m,d)
    opts=flags()
    with mj.Renderer(m,width=w,height=h) as renderer:
        renderer.update_scene(d,camera=name,scene_option=opts)
        rgb=renderer.render().copy()
    with mj.Renderer(m,width=dw,height=dh) as renderer:
        renderer.enable_depth_rendering()
        renderer.update_scene(d,camera=dc,scene_option=opts)
        raw=renderer.render().copy().astype('<f4')
    f=focal(m,name,h)
    fd=focal(m,dc,dh)
    raw[(raw<lo)|(raw>hi)|~np.isfinite(raw)]=np.nan
    # Nearest-depth reprojection for co-located ideal pinholes, including invalid border.
    ix=np.rint((np.arange(w)-(w-1)/2)*fd/f+(dw-1)/2).astype(int)
    iy=np.rint((np.arange(h)-(h-1)/2)*fd/f+(dh-1)/2).astype(int)
    dep=raw[np.clip(iy,0,dh-1)[:,None],np.clip(ix,0,dw-1)]
    dep[:,(ix<0)|(ix>=dw)]=np.nan
    dep[(iy<0)|(iy>=dh),:]=np.nan
    idx=m.camera(name).id
    meta=dict(camera=name,depth_camera=dc,width=w,height=h,fx=f,fy=f,cx=(w-1)/2,cy=(h-1)/2,
              depth_shape=[dh,dw],depth_focal_px=fd,depth_range_m=[lo,hi],time=float(d.time),
              depth_convention='axial m, ideal pinhole, co-located at RGB origin, registered nearest, NaN invalid',
              world_cam_pos=d.cam_xpos[idx].tolist(),world_cam_rot=d.cam_xmat[idx].reshape(3,3).tolist(),
              pose_convention='OpenGL X right, Y up, view -Z',rgb_sha256=sha(rgb.tobytes()),
              depth_sha256=sha(dep.tobytes()),scene_xml_sha256=sha((run/'scene.xml').read_bytes()),
              snapshot_qpos_sha256=sha(d.qpos.astype('<f8').tobytes()))
    Image.fromarray(rgb).save(out/'input.png')
    np.save(out/'depth.npy',dep)
    np.save(out/'qpos.npy',d.qpos)
    if head:
        np.save(out/'nfov.npy',raw)
    write(out/'capture.json',meta)
    print('capture',name,meta['time'],meta['world_cam_pos'],flush=True)
    return meta

if __name__=='__main__':
    import sys
    out=Path(sys.argv[1])
    out.mkdir()
    style=int(sys.argv[2])
    scene=ROOT/'u_kitchen'/('cpu_snapshot' if style==9 else 'style4_snapshot')
    m=add_rig(scene,out)
    d=initialize(m,scene)
    print(m.nq,m.nu,m.ngeom,d.site('fyp_tcp').xpos, d.body('obj_main').xpos, m.opt.timestep)
    print('contacts',[(m.geom(c.geom1).name,m.geom(c.geom2).name) for c in d.contact if 'l1_' in m.geom(c.geom1).name+m.geom(c.geom2).name][:20])
    mj.mj_saveModel(m,str(out/'scene.mjb'),None)
    capture(m,d,out,'head')

