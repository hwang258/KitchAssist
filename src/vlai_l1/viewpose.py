"""Test clear survey joint poses in the full kitchen, offline only."""
import numpy as np,sys,mujoco as mj
from pathlib import Path
from rig import capture
import shutil
fr=sys.argv[1]=='fridge'
src=Path('fridge_full02' if fr else 'faucet03')
xml=src/('fridge_scene.xml' if fr else 'scene.xml')
m=mj.MjModel.from_xml_path(str(xml));m.vis.global_.offwidth=1280;m.vis.global_.offheight=720
d=mj.MjData(m)
q0=np.load(src/'init_state.npz')['qpos']
def check(q):
    d.qpos[9:16]=q
    mj.mj_forward(m,d)
    return [(m.geom(c.geom1).name,m.geom(c.geom2).name) for c in d.contact if 'l1_' in m.geom(c.geom1).name+m.geom(c.geom2).name]
for sign in [0,1]:
    d.qpos[:]=q0;d.qpos[-1]=sign*(.76 if fr else .505)
    goal=q0[9:16].copy() if not sign else ([-1.0044,.4768,-.5902,1.7185,1.4682,-.70045,1.38842] if fr else [.90228,1.82175,-1.00557,.89833,.46370,.37759,-.75091])
    goal=np.asarray(goal)
    for i,delta in enumerate(([[.0,0,0,0,0,0,0],[-.23,0,0,0,0,0,0],[.12,0,0,0,0,0,0]] if fr else [[.47,0,0,0,0,0,0],[.68,-.05,0,0,0,0,0],[.25,.18,0,-.13,0,0,0]])):
        start=goal+delta
        con=next((c for q in np.linspace(start,goal,21) if (c:=check(q))),[])
        print(sign,i,start,con[:2])
        if not con:
            check(start)
            out=Path('survey')/(sys.argv[1]+str(sign)+'_'+str(i))
            out.mkdir(exist_ok=True,parents=True);shutil.copyfile(xml,out/'scene.xml')
            capture(m,d,out,'head')
