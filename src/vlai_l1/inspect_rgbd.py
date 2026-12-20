"""Render offline sensor checks. Probe poses are not task outputs."""
from pathlib import Path
import numpy as np, mujoco as mj, json,sys,shutil
from rig import capture
from layout import PARK,LEFT
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares

def solve(m,q,tip,ori):
    ik=mj.MjData(m)
    idx=m.site('fyp_tcp').id
    def res(x):
        ik.qpos[9:16]=x
        mj.mj_kinematics(m,ik);mj.mj_comPos(m,ik)
        return np.r_[ik.site_xpos[idx]-tip,.22*R.from_matrix(ori@ik.site_xmat[idx].reshape(3,3).T).as_rotvec(),.0005*(x-q)]
    sol=least_squares(res,q,bounds=(m.jnt_range[9:16,0]+.006,m.jnt_range[9:16,1]-.006),gtol=1e-10)
    return sol.x,np.linalg.norm(sol.fun[:3])
def probe(task):
    fr=task=='fridge'
    src=Path('fridge_full02' if fr else 'faucet03')
    xml=src/('fridge_scene.xml' if fr else 'scene.xml')
    m=mj.MjModel.from_xml_path(str(xml));m.vis.global_.offwidth=1280;m.vis.global_.offheight=720
    d=mj.MjData(m)
    print(m.jnt_range[9:16])
    for sign in (0,1):
        angle=sign*(.76 if fr else .505)
        out=Path('sense')/(task+str(sign))
        out.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(xml,out/'scene.xml')
        d.qpos[:]=np.load(src/'init_state.npz')['qpos']
        d.qpos[-1]=angle
        d.qpos[9:16]=[-.35,-.45,.1,1.25,0,0,0] if fr else [-.12,-.35,.2,1.2,0,0,0]
        mj.mj_forward(m,d)
        g=m.geom('fyp_fridge_handle' if fr else 'sink_island_group_handle_main').id
        target=d.geom_xpos[g].copy()+([0.,0.,.047086] if fr else -.07*d.geom_xmat[g].reshape(3,3)[:,1])
        print(out,'reference_for_eval',target,'anchor',d.xanchor[18],'contacts', [(m.geom(c.geom1).name,m.geom(c.geom2).name) for c in d.contact][:6])
        capture(m,d,out,'head')
        ori=R.from_euler('z',-angle).as_matrix()@R.from_euler('y',.5166-.13017*angle/.76).as_matrix()@np.array([[0,0,1],[1,0,0],[0,1,0]]) if fr else R.from_rotvec([.65-.40*angle,0,0]).as_matrix()@np.array([[0.,1.,0.],[0.,0.,-1.],[-1.,0.,0.]])
        tip=target-.06*ori[:,2] if fr else target+[0,.040,.058]
        qv=np.load(src/'trajectory.npz')['qpos'][((445 if fr else 630) if sign else 0),9:16]
        d.qpos[9:16],err=solve(m,qv,tip,ori); mj.mj_forward(m,d)
        print('probe wrist',d.qpos[9:16],err,'contacts',[(m.geom(c.geom1).name,m.geom(c.geom2).name) for c in d.contact][:6])
        capture(m,d,out,'wrist')
if __name__=='__main__':probe(sys.argv[1])
