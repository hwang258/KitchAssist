"""Replay the recorded full-scene qpos. The two onboard views are for observation."""
from pathlib import Path
import argparse, json, numpy as np, imageio.v2 as im
import mujoco as mj
from rig import HEAD,WRIST,flags,write
from replay import cam

def render(path,stills):
    fridge=(path/'fridge_scene.xml').exists()
    m=mj.MjModel.from_xml_path(str(path/('fridge_scene.xml' if fridge else 'scene.xml')))
    d=mj.MjData(m)
    m.vis.global_.offwidth=max(800,m.vis.global_.offwidth)
    m.vis.global_.offheight=max(450,m.vis.global_.offheight)
    assert m.nu==16 and m.neq==2
    assert m.cam_bodyid[m.camera(WRIST).id]==m.body('l1_right_hand').id
    assert m.cam_bodyid[m.camera(HEAD).id]==m.body('l1_body_link0').id
    hinge=m.joint('fyp_fridge_hinge' if fridge else 'sink_island_group_handle_joint').qposadr[0]
    handle=m.geom('fyp_fridge_handle' if fridge else 'sink_island_group_handle_main').id
    poses=np.load(path/'trajectory.npz')
    q=poses['qpos']; dt=float(poses['dt'])
    assert abs(dt-.05)<1e-8 and len(q)*50==len(np.load(path/'actuation.npz')['ctrl'])
    trace=json.loads((path/'trace.json').read_text())
    assert len(trace)==len(q)*(1 if fridge else 5)
    samples=[dict(phase=trace[i if fridge else 5*i]['phase'],time=i*dt,angle=float(v[hinge])) for i,v in enumerate(q)]
    write(path/'fixture_frames.json',samples)
    obs=flags()
    d.qpos[:]=q[0]; mj.mj_forward(m,d)
    print('target start', d.geom_xpos[handle],'head',d.cam_xpos[m.camera(HEAD).id],flush=True)
    wide=cam([5.29,-2.94,1.065],1.52,27,-20) if fridge else cam([3.17,-2.13,1.115],1.11,-42,-18)
    def panel(r,i):
        d.qpos[:]=q[i];mj.mj_forward(m,d)
        focus=d.geom_xpos[handle].copy()
        if fridge: focus[2]+=.047
        close=cam(focus,.55,54,-23) if fridge else cam(focus,.39,-23,-21)
        views=[]
        for v in [wide,close,HEAD,WRIST]:
            r.update_scene(d,camera=v,scene_option=obs)
            views.append(r.render().copy())
        return np.vstack((np.hstack(views[:2]),np.hstack(views[2:])))
    with mj.Renderer(m,width=800,height=450) as r:
        for name,i in [('begin',0),('open',int(q[:,hinge].argmax())),('end',len(q)-1)]:
            im.imwrite(path/('panels_'+name+'.jpg'),panel(r,i),quality=92)
        if stills:return
        with im.get_writer(path/'fixture_raw.mp4','FFMPEG',fps=20,codec='libx264',quality=8,
                        macro_block_size=1,ffmpeg_params=['-threads','4','-preset','fast','-movflags','+faststart']) as w:
            for i in range(len(q)):
                w.append_data(panel(r,i))
                if i%200==0:print(i,'/',len(q),flush=True)
    print('complete',path,len(q),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--stills',action='store_true')
    a=p.parse_args()
    render(a.folder,a.stills)

