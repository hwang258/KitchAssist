"""RoboCasa U layout, two observation points, VLAI L1 IK + PD control.
Only RGB-D measurements provide targets. Object pose and contacts are for evaluation.
"""
import argparse, os, json, subprocess, sys, shutil
from pathlib import Path
import mujoco as mj
import numpy as np
from rig import initialize, ROOT, add_rig, capture, sha, write

from layout import REV, URDF, LIFT, GOAL, SEED
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import uuid,time
here=Path(__file__).resolve().parent

class Cached:
    def get(self,out,**kw):
        q=here/'queue'
        f=q/uuid.uuid4().hex
        f.write_text(json.dumps(dict(out=str(out.resolve()),**kw)))
        f.rename(f.with_suffix('.request'))
        reply=f.with_suffix('.response')
        end=time.time()+220
        while not reply.exists():
            if time.time()>end:raise TimeoutError('Check session.py')
            time.sleep(.1)
        gate=json.loads(reply.read_text())
        reply.unlink()
        print('gate',out,gate.get('xyz'),gate.get('reason'),flush=True)
        return gate
    def close(self): pass

class Vision:
    def __init__(self):
        env=os.environ.copy()
        env.pop('PYTHONPATH',None)
        env.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
        self.proc=subprocess.Popen([str(ROOT/'venv-pi05/bin/python'),'-u',str(Path(__file__).with_name('vision.py'))],
                            env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    def get(self,out,**kw):
        self.proc.stdin.write(json.dumps(dict(out=str(out),**kw))+'\n')
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            if line.startswith('GATE '):
                r=json.loads(line[5:])
                print(out.name, 'gate', r.get('score'), r.get('xyz'),r.get('reason'),flush=True)
                return r
        raise RuntimeError('vision worker exited')
    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=60)

def grip(est):
    return np.array(est['xyz'])+[est['rim_radius'],0.,-.010]

def read_image(m,d,out,side,worker,prior=None,bias=0.):
    meta=capture(m,d,out,side)
    if bias:
        # Deliberate calibration-error case only. Actual rendered pixels remain unchanged.
        meta['true_world_cam_pos']=meta['world_cam_pos'].copy()
        meta['world_cam_pos'][0]+=bias/1000
        meta['injected_x_extrinsic_bias_mm']=bias
        write(out/side/'capture.json',meta)
    gate=worker.get(out/side,prior=prior)
    for k in ['camera','snapshot_qpos_sha256','scene_xml_sha256','depth_sha256','rgb_sha256']:
        if meta[k]!=gate[k]: raise RuntimeError('capture mismatch: '+k)
    if gate['snapshot_qpos_sha256']!=sha(d.qpos.astype('<f8').tobytes()):
        raise RuntimeError('stale observation')
    return gate

def one(worker,out,style,mode,bias):
    out.mkdir(parents=True)
    scene=ROOT/'u_kitchen'/('cpu_snapshot' if style==9 else 'style4_snapshot')
    # The cache is created by rig.py from the original XML. Cold runs also work.
    cache=here/f'model{style}'
    if os.environ.get("L1_CACHE") and (cache/'scene.mjb').exists():
        shutil.copyfile(cache/'scene.xml',out/'scene.xml')
        model=mj.MjModel.from_binary_path(str(cache/'scene.mjb'))
    else:
        model=add_rig(scene,out)
    print('RUN',out,style,mode,bias,mj.__version__,flush=True)
    data=initialize(model,scene)
    ik=mj.MjData(model)
    np.savez(out/'init_state.npz',qpos=data.qpos,qvel=data.qvel,time=data.time)
    config=dict(robot='VLAI L1 XArm V10',vlai_rev=REV,urdf_sha256=sha(URDF.read_bytes()),lift_m=LIFT,mode=mode,style=style,layout=6,scene_seed=42,head_x_bias_mm=bias,scene=str(scene),mujoco=mj.__version__,
                input_scene_sha256=sha((scene/'scene.xml').read_bytes()),source={p.name:sha(p.read_bytes()) for p in 
                (Path(__file__),Path(__file__).with_name('rig.py'),Path(__file__).with_name('vision.py'),Path(__file__).with_name('convert.py'),Path(__file__).with_name('layout.py'))})
    write(out/'config.json',config)
    head=read_image(model,data,out,'head',worker,bias=bias)
    blank=worker.get(out/'head',blank=True)
    if not head['allowed']:
        write(out/'result.json',dict(config,success=False,reason=head['reason'],stage='head'))
        return
    joints = [model.joint(f"l1_right_joint{i}") for i in range(1, 8)]
    adr = np.array([j.qposadr[0] for j in joints])
    dof = np.array([j.dofadr[0] for j in joints])
    motors = np.array([model.actuator(f"right_joint{i}_ctrl").id for i in range(1, 8)])
    fingers=model.actuator("right_finger1_ctrl").id
    assert fingers==15 and list(adr)==list(range(9,16))
    site=model.site("fyp_tcp").id
    parked=data.qpos[:7].copy()
    park_motors=np.array([model.actuator(f"left_joint{i}_ctrl").id for i in range(1,8)])
    cup = model.body("obj_main").id
    obj_geoms = set(np.flatnonzero(model.geom_bodyid == cup))
    finger_geoms=[{model.geom('l1_right_'+side+'_finger_collision').id} for side in ('right','left')]
    if not obj_geoms or not all(finger_geoms):
        raise ValueError("Expected the cup and two L1 fingers")
    base = model.body("l1_body_link0").id
    base0 = data.xpos[base].copy()

    rot=GOAL
    cup0=data.xpos[cup].copy()
    grasp=grip(head)
    wrist=None
    pre=grasp+[0.,0.,.115]
    poses=[('approach',pre,10.,.04),('inspect',pre,.40,.04)]
    seed = data.qpos[adr].copy()
    ik.qpos[:] = data.qpos
    jpos = np.zeros((3, model.nv))
    jrot = np.zeros_like(jpos)
    lower = np.array([j.range[0] for j in joints]) + .005
    upper = np.array([j.range[1] for j in joints]) - .005

    def solve(point):
        def err(q):
            ik.qpos[adr]=q
            mj.mj_kinematics(model,ik)
            mj.mj_comPos(model,ik)
            cur=ik.site_xmat[site].reshape(3,3)
            return np.r_[point-ik.site_xpos[site],.22*Rotation.from_matrix(rot@cur.T).as_rotvec()]
        q0=ik.qpos[adr].copy()
        if phase=='approach':
            q0=np.array(SEED)
        def reg(q):
            return np.r_[err(q),.0004*(q-q0)]
        sol=least_squares(reg,q0,bounds=(lower,upper),max_nfev=250,gtol=2e-10,ftol=1e-11,xtol=1e-10)
        residual=np.linalg.norm(err(sol.x))
        return sol.x,float(residual)

    frames = []
    trace = []
    dt = model.opt.timestep
    rendered_every = max(1, round(.05 / dt))
    step = 0
    kp=np.array([460,460,280,350,95,90,80])
    kd=np.array([28,28,12,14,1.8,1.65,1.65])
    unintended=set()
    controls=[]
    speeds=np.zeros(18)
    grip0=.038
    ik_res={}
    for phase, point, duration, opening in poses:

        if phase=='align':
            point=grasp+[0.,0.,.115]
        goal, residual = solve(point)
        ik_res[phase]=residual
        print('joints',phase,goal.round(5), 'max v',round(1.5*np.max(abs(seed-goal)[:6])/duration,4),flush=True)
        if residual > .005:
            print('IK warning',phase,residual,flush=True)
        print(phase, "ik error m", residual, flush=True)
        count = round(duration / dt)
        for k in range(count):
            t = (k + 1) / count
            blend = t*t*(3-2*t)
            desired = seed + blend*(goal-seed)
            qvel_desired = 6*t*(1-t)*(goal-seed)/duration
            data.ctrl[motors] = np.clip(kp*(desired-data.qpos[adr]) + kd*(qvel_desired-data.qvel[dof])
                                       + data.qfrc_bias[dof], *model.actuator_ctrlrange[motors].T)
            data.ctrl[park_motors]=np.clip(kp*(parked-data.qpos[:7])-kd*data.qvel[:7]+data.qfrc_bias[:7],*model.actuator_ctrlrange[park_motors].T)
            data.ctrl[fingers]=grip0+blend*(opening-grip0)
            controls.append(data.ctrl.copy())
            if step%rendered_every==0:frames.append(data.qpos.copy())
            mj.mj_step(model, data)
            speeds=np.maximum(speeds,abs(data.qvel[:18]))
            if step % rendered_every == 0:
                forces = [0., 0.]
                for ci, c in enumerate(data.contact):
                    a,b = int(c.geom1), int(c.geom2)
                    na,nb=model.geom(a).name,model.geom(b).name
                    if 'l1_' in na+nb and not (a in obj_geoms or b in obj_geoms):
                        unintended.add((na,nb))
                    if a not in obj_geoms and b not in obj_geoms:
                        continue
                    other = b if a in obj_geoms else a
                    for side, members in enumerate(finger_geoms):
                        if other in members:
                            wrench = np.zeros(6)
                            mj.mj_contactForce(model, data, ci, wrench)
                            forces[side] += max(0., wrench[0])
                trace.append(dict(step=step,phase=phase, time=float(data.time-dt),
                                  lift_m=float(data.xpos[cup,2]-cup0[2]), cup=data.xpos[cup].tolist(),
                                  gripper=data.site_xpos[site].tolist(), finger_cup_contact_N=forces,
                                  base_delta_m=float(np.linalg.norm(data.xpos[base]-base0))))

            step += 1
        print('actual',phase,np.round(data.site_xpos[site],5),'target',np.round(point,5),'fingers',np.round(data.qpos[16:18],5),'lift',trace[-1]['lift_m'],flush=True)
        seed = goal.copy()
        grip0=opening

        if phase=='inspect':
            if mode=='dual':
                wrist=read_image(model,data,out,'wrist',worker,prior=head)
                if not wrist['allowed']:
                    write(out/'result.json',dict(config,success=False,stage='wrist',reason=wrist['reason']))
                    write(out/'trace.json',trace)
                    np.savez_compressed(out/'trajectory.npz',qpos=np.array(frames),dt=rendered_every*dt)
                    return
                grasp=grip(wrist)
            poses.extend([('align',grasp+[0.,0.,.115],2.25,.04),
                          ('descend',grasp,4.,.04), ('close',grasp,1.,0.),
                          ('lift',grasp+[0,0,.105],4.,0.),('hold',grasp+[0,0,.105],1.,0.),
                          ('lower',grasp,4.,0.),('release',grasp,1.,.04),('retreat',grasp+[0,0,.115],4.,.04)])
    hold = [r for r in trace if r["phase"] == "hold"]
    checks = dict(held_over_4cm=all(r["lift_m"] > .04 for r in hold),
                  bilateral_contact_each_hold_frame=all(min(r["finger_cup_contact_N"]) > .02 for r in hold),
                  base_stationary=max(r["base_delta_m"] for r in trace) < .001,
                  final_on_counter=abs(trace[-1]["lift_m"]) < .008 and max(trace[-1]["finger_cup_contact_N"]) == 0)

    checks['full_hold']=len(hold)==20
    supported=set()
    for c in data.contact:
        a,b=int(c.geom1),int(c.geom2)
        if a in obj_geoms or b in obj_geoms:
            supported.add(model.geom(b if a in obj_geoms else a).name)
    checks['island_support']=any(n.startswith('island_island_group_top_') or 'counter' in n for n in supported)
    print('other contacts',unintended)
    np.savez_compressed(out/'actuation.npz',ctrl=np.array(controls),dt=dt)
    result=dict(config,max_qvel=speeds.tolist(),ik_residual=ik_res,other_robot_contacts=sorted(unintended),controller='camera rim, waypoint IK and torque PD, frictional pinch',
                support=sorted(supported),head_target_m=grip(head).tolist(),target_grasp_world_m=grasp.tolist(),
                correction_mm=float(np.linalg.norm(grasp-grip(head))*1000),
                blank_rejected=not blank['allowed'],cup_start=cup0.tolist(),hold_frames=len(hold),
                sampled_hz=1/(rendered_every*dt),min_hold_lift_m=min(r['lift_m'] for r in hold),
                min_hold_finger_normal_N=np.min([r['finger_cup_contact_N'] for r in hold],axis=0).tolist(),
                checks=checks,success=all(checks.values()))
    np.savez_compressed(out/'trajectory.npz',qpos=np.array(frames),dt=rendered_every*dt)
    write(out/'trace.json',trace)
    write(out/'result.json',result)
    print('RESULT',out.name,result['success'],result['min_hold_lift_m'],result['correction_mm'],checks,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('batch',type=Path)
    ap.add_argument('cases',nargs='+',help='style-mode-bias in mm, e.g. 9-dual-0 9-head-0')
    a=ap.parse_args()
    a.batch.mkdir(parents=True,exist_ok=False)
    worker=Cached() if os.environ.get("L1_SESSION") else Vision()
    try:
        for case in a.cases:
            style,mode,bias=case.split('-')
            assert mode in ['head','dual'] and int(style) in (4,9)
            one(worker,a.batch/case,int(style),mode,float(bias))
    finally:
        worker.close()



