"""Rebuild the existing two-leaf RoboCasa fridge proxy with the L1.

The default check verifies IK from 60 mm standoff to handle contact.
--pull tests opening, closing and releasing by finger contact from pregrasp.
Targets come from fixture geometry. The mounted RGB-D views are observational.
"""
from pathlib import Path
import argparse, json
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
import convert
from layout import LEFT, BASE, CENTRE, pose, xf, REV


def rz(a):
    return R.from_euler('z',a).as_matrix()


def prepare(src,out):
    doc=ET.parse(src)
    r=doc.getroot()
    for tag in ('actuator','sensor','equality'):
        for node in r.findall(tag): r.remove(node)
    w=r.find('worldbody')
    for n in ('left_eef_target','right_eef_target','robot0_base'):
        node=w.find(f"body[@name='{n}']")
        if node is not None: w.remove(node)
    for n in list(w.findall('camera'))+list(r.find('asset')):
        if n.get('name','').startswith(('robot0_','mobilebase0_','gripper0_')):
            (w if n.tag=='camera' else r.find('asset')).remove(n)
    # Freeze idle kitchen fixtures in the snapshot pose. Keep all of their
    # geoms (including collision). Only the task hinge moves in the kitchen.
    fixed=[]
    for b in w.iter('body'):
        for joint in list(b.findall('joint')):
            if joint.get('name')!='fyp_fridge_hinge':
                assert float(joint.get('ref','0'))==0
                fixed.append(joint.get('name'))
                b.remove(joint)
    (out/'fixed_joints.json').write_text(json.dumps(fixed,indent=2))
    print('Frozen non-task joints:',len(fixed),flush=True)
    vis=r.find('visual')
    if vis.find('global') is None: ET.SubElement(vis,'global',offwidth='1280',offheight='720')
    convert.attach(r)
    # Rigid whole-robot placement keeps the cup experiment's mount transforms.
    turn=rz(np.pi/2+.032643)
    station=np.array([5.155936,-2.63692,CENTRE[2]])
    base=pose(station-turn@CENTRE,turn)@BASE
    w.find("body[@name='l1_base_link']").attrib.update(xf(base))
    scene=out/'fridge_scene.xml'
    doc.write(scene,encoding='utf-8')
    return mj.MjModel.from_xml_path(str(scene))


def check(m,out,pull,images):
    assert m.nu==16 and m.neq==2 and m.joint('l1_right_joint1').qposadr[0]==9
    d=mj.MjData(m)
    d.qpos[:9]=LEFT+[.024,-.024]
    d.qpos[16:18]=[.029,-.029]
    d.ctrl[[7,15]]=[.024,.029]
    tcp=m.site('fyp_tcp').id
    handle=m.geom('fyp_fridge_handle').id
    hinge=m.joint('fyp_fridge_hinge')
    fingers=[m.geom('l1_right_'+k+'_finger_collision').id for k in ('left','right')]
    mj.mj_forward(m,d)
    origin=d.xanchor[hinge.id].copy()
    target=d.geom_xpos[handle].copy()+[0.,0.,.047086]
    # Grip 47.086 mm above centre. Vary wrist pitch while following hinge yaw.
    orientation=np.array([[0,0,1],[1,0,0],[0,1,0]])
    lim=np.array([m.joint(f'l1_right_joint{i}').range for i in range(1,8)])
    seed=np.array([-.21,1.23,-.704,.812,1.291,.489,.566])
    ik=mj.MjData(m)
    ik.qpos[:]=d.qpos
    way=[]
    for a,gap in [(0,.060),(0,.030),(0,0)]+([(a,0) for a in np.linspace(.04,.76,19)] if pull else []):
        rot=rz(-a)@R.from_euler('y',.5166-.13017*a/.76).as_matrix()@orientation
        tip=origin+rz(-a)@(target-origin)-gap*rot[:,2]
        def residual(q):
            ik.qpos[9:16]=q
            mj.mj_kinematics(m,ik)
            mj.mj_comPos(m,ik)
            return np.r_[ik.site_xpos[tcp]-tip,.22*R.from_matrix(rot@ik.site_xmat[tcp].reshape(3,3).T).as_rotvec(),.0005*(q-seed)]
        sol=least_squares(residual,seed,bounds=(lim[:,0]+.008,lim[:,1]-.008),gtol=1e-10)
        seed=sol.x
        way.append(dict(angle=float(a),gap=gap,q=seed.tolist(),err_m=float(np.linalg.norm(sol.fun[:3])),err_rad=float(np.linalg.norm(sol.fun[3:6])/.22)))
    result=dict(urdf_revision=REV,robot='VLAI L1',fixture='two-leaf proxy, passive hinge',
        mode='known handle geometry, no camera feedback',handle=(target-[0.,0.,.047086]).tolist(),grasp_point=target.tolist(),
        reachable=all(k['err_m']<.002 and k['err_rad']<.02 for k in way[:3]),
        waypoints=way,arc_reachable=all(k['err_m']<.002 and k['err_rad']<.02 for k in way) if pull else None,
        cameras=[m.camera(i).name for i in range(m.ncam)])
    d.qpos[9:16]=way[0]['q']
    mj.mj_forward(m,d)
    def contacts():
        return [(m.geom(c.geom1).name,m.geom(c.geom2).name) for c in d.contact
                if any(m.geom(i).name.startswith('l1_') for i in c.geom)]
    result['initial_contacts']=contacts()
    np.savez_compressed(out/'init_state.npz',qpos=d.qpos,qvel=d.qvel,ctrl=d.ctrl)
    def save():
        (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        print({k:v for k,v in result.items() if k!='waypoints'},flush=True)
    save()
    def picture(label):
        if not images:return
        from rig import flags,HEAD,WRIST
        import imageio.v2 as im
        with mj.Renderer(m,540,960) as rend:
            for name,cam in [('view','fyp_fridge_camera'),('head',HEAD),('wrist',WRIST)]:
                rend.update_scene(d,camera=cam,scene_option=flags())
                im.imwrite(out/(label+'_'+name+'.png'),rend.render())
    picture('start')
    if not pull or not result['arc_reachable']:return
    # Change only robot controls from here. The fridge joint receives no inputs.
    kp=np.array([460,460,280,350,95,90,80])
    kd=np.array([28,28,12,14,1.8,1.65,1.65])
    plan=[('approach',way[1],.029),('align',way[2],.029),('pinch',way[2],0.)]
    plan+=[('pull',w,0.) for w in way[3:]]+[('hold',way[-1],0.)]
    plan+=[('close',w,0.) for w in way[-2:1:-1]]+[('release',way[2],.029),('withdraw',way[1],.029),('withdraw',way[0],.029)]
    speed=np.zeros(18)
    frames=[]; trace=[]; controls=[]; other=set()
    q0=np.array(way[0]['q']); g0=.029
    i=0
    for phase,w,g in plan:
        delta=np.array(w['q'])-q0
        dur=max(.35 if phase in ('pull','close') else .8,1.5*max(abs(delta[:6]))/.17)
        count=int(np.ceil(dur/.05))*50
        for k in range(count):
            t=(k+1)/count
            s=t*t*(3-2*t)
            q=q0+s*delta
            v=6*t*(1-t)*delta/(count*m.opt.timestep)
            d.ctrl[:7]=kp*(LEFT-d.qpos[:7])-kd*d.qvel[:7]+d.qfrc_bias[:7]
            d.ctrl[8:15]=kp*(q-d.qpos[9:16])+kd*(v-d.qvel[9:16])+d.qfrc_bias[9:16]
            d.ctrl[15]=g0+s*(g-g0)
            d.ctrl[:]=np.clip(d.ctrl,*m.actuator_ctrlrange.T)
            controls.append(d.ctrl.copy())
            if i%50==0:frames.append(d.qpos.copy())
            mj.mj_step(m,d)
            speed=np.maximum(speed,abs(d.qvel[:18]))
            if i%50==0:
                touches=[any({c.geom1,c.geom2}=={handle,b} for c in d.contact) for b in fingers]
                for x in contacts():
                    if 'fyp_fridge_handle' not in x:other.add(x)
                trace.append(dict(phase=phase,time=i*.001,angle=float(d.qpos[hinge.qposadr[0]]),
                       contact=touches,tcp_grasp_distance_m=float(np.linalg.norm(d.site_xpos[tcp]-d.geom_xpos[handle]-[0.,0.,.047086]))))
            i+=1
        q0=q0+delta; g0=g
        if phase in ('hold','pinch'): picture(phase)
    np.savez_compressed(out/'trajectory.npz',qpos=frames,dt=.05)
    np.savez_compressed(out/'actuation.npz',ctrl=controls,dt=m.opt.timestep)
    (out/'trace.json').write_text(json.dumps(trace,indent=2))
    picture('withdraw')
    held=min(x['angle'] for x in trace if x['phase']=='hold')
    paired=sum(all(x['contact']) for x in trace if x['phase']=='pull')
    closed=max(x['angle'] for x in trace if x['phase']=='withdraw')
    pushed=sum(all(x['contact']) for x in trace if x['phase']=='close')
    result.update(max_withdraw_angle=closed,bilateral_close_samples=pushed,success=held>.7 and paired>0 and pushed>0 and closed<.1)
    result.update(min_hold_rad=held,bilateral_pull_samples=paired,other_contacts=sorted(other),
                  open_pass=held>.70 and paired>0,close_pass=pushed>0 and closed<.1,original_open_angle_pass=held>.70,
                  max_abs_velocity=speed.tolist())
    save()



if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('outdir',type=Path)
    p.add_argument('--pull',action='store_true')
    p.add_argument('--images',action='store_true')
    args=p.parse_args()
    args.outdir.mkdir(parents=True,exist_ok=False)
    check(prepare(args.source,args.outdir),args.outdir,args.pull,args.images)
