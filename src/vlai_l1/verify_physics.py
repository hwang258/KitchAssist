"""Re-integrate only saved controls from the original state. No qpos playback."""
import sys
from pathlib import Path
import mujoco as mj
import numpy as np
from rig import write
import json

def verify(folder):
    run=json.loads((folder/'result.json').read_text())
    base=Path(__file__).resolve().parent/f"model{run['style']}"
    cached=(base/'scene.mjb').exists() and (base/'scene.xml').read_bytes()==(folder/'scene.xml').read_bytes()
    m=(mj.MjModel.from_binary_path(str(base/'scene.mjb')) if cached
       else mj.MjModel.from_xml_path(str(folder/'scene.xml')))
    d=mj.MjData(m)
    with np.load(folder/'init_state.npz') as v:
        d.qpos[:]=v['qpos']
        d.qvel[:]=v['qvel']
    d.ctrl[[7,15]]=[.024,.038]
    mj.mj_forward(m,d)  # initialize()
    mj.mj_forward(m,d)  # capture(head)
    object_id=m.body('obj_main').id
    start=d.xpos[object_id,2]
    ctrl=np.load(folder/'actuation.npz')['ctrl']
    reference=np.load(folder/'trajectory.npz')['qpos']
    trace=json.loads((folder/'trace.json').read_text())
    err=arm_err=cup_err=0.
    first=None
    heights=[]
    contact=[]
    fingers=[m.geom(f'l1_right_{side}_finger_collision').id for side in ['right','left']]
    for i,u in enumerate(ctrl):
        if i==10400 and run['mode']=='dual': mj.mj_forward(m,d)  # capture(wrist)
        if i%50==0:
            diff=np.abs(d.qpos-reference[i//50])
            err=max(err,float(diff.max()))
            arm_err=max(arm_err,float(diff[:18].max()))
            if first is None and err>1e-10: first=i
        d.ctrl[:]=u
        mj.mj_step(m,d)
        if i%50==0:
            cup_err=max(cup_err,float(np.linalg.norm(d.xpos[object_id]-trace[i//50]['cup'])))
        if trace[i//50]['phase']=='hold':
            heights.append(float(d.xpos[object_id,2]-start))
            forces=[0.,0.]
            for j,c in enumerate(d.contact):
                a,b=c.geom1,c.geom2
                if m.geom_bodyid[a]==object_id:a,b=b,a
                if m.geom_bodyid[b]==object_id and a in fingers:
                    force=np.zeros(6)
                    mj.mj_contactForce(m,d,j,force)
                    forces[fingers.index(a)]+=max(0.,force[0])
            contact.append(min(forces)>.02)
    support=[]
    for c in d.contact:
        a,b=c.geom1,c.geom2
        if m.geom_bodyid[a]==object_id:a,b=b,a
        if m.geom_bodyid[b]==object_id:support.append(m.geom(a).name)
    restored=abs(d.xpos[object_id,2]-start)<.008 and any(n.startswith('island_island_group_top_') or 'counter' in n for n in support) and not any('finger' in n for n in support)
    success=bool(len(contact)==1000 and all(contact) and min(heights)>.04 and restored)
    out=dict(physics_steps=len(ctrl),hold_steps=len(heights),min_height_m=min(heights),
             bilateral_over_threshold_steps=int(sum(contact)),max_abs_qpos_diff=err,controls_only=True,
             max_abs_robot_qpos_diff=arm_err,max_cup_error_m=cup_err,first_drift_gt_1e10_inv=first,
             cache_used=cached,restored=bool(restored),success=success,expected_success=run['success'])
    write(folder/'physics_recheck.json',out)
    print(folder,out,flush=True)
    return err<=1e-6 and success==run['success']
if __name__=='__main__':
    assert len(sys.argv)>1
    checks=[verify(Path(run)) for run in sys.argv[1:]]
    sys.exit(0 if all(checks) else 1)

