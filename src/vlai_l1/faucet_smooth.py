"""Operate the original RoboCasa sink by L1 contact from a lateral fixed station."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
import convert as c
import layout as l
from scipy.spatial.transform import Rotation as Rot

def scene(src,out,reduced):
    doc=ET.parse(src)
    r=doc.getroot()
    for tag in ('sensor','actuator','equality'):
        for child in r.findall(tag): r.remove(child)
    w=r.find('worldbody')
    for el in list(w):
        name=el.get('name','')
        if name in ('robot0_base','left_eef_target','right_eef_target') or el.tag=='camera':
            w.remove(el)
        elif reduced and name not in ('sink_island_group_main','island_island_group_main'):
            w.remove(el)
    fixed=[]
    for b in w.iter('body'):
        for joint in list(b.findall('joint')):
            if joint.get('name')!='sink_island_group_handle_joint':
                assert float(joint.get('ref','0'))==0
                fixed.append(joint.get('name'))
                b.remove(joint)
    (out/'fixed_joints.json').write_text(json.dumps(fixed,indent=2))
    if reduced:
        for el in list(r):
            if el.tag not in ('option','worldbody','compiler','asset'):r.remove(el)
        for b in w.iter('body'):
            for g in list(b.findall('geom')):
                if g.get('type')=='mesh':b.remove(g)
                else:g.attrib.pop('material',None)
        r.find('asset').clear()
    for a in list(r.find('asset')):
        if a.get('name','').startswith(('robot0_','mobilebase0_','gripper0_')):r.find('asset').remove(a)
    yaw=Rot.from_rotvec([0,0,np.pi/2]).as_matrix()
    c.CENTRE=np.array([3.10,-1.750,.06358])
    c.BASE=l.pose(c.CENTRE+yaw@(l.BASE[:3,3]-l.CENTRE),yaw@l.BASE[:3,:3])
    c.LIFT=l.LIFT=.305
    c.attach(r)
    if reduced:
        import shutil
        r.find('compiler').set('meshdir','.')
        for mesh in r.find('asset').findall('mesh'):
            asset=Path(mesh.get('file')); shutil.copy2(asset,out/asset.name);mesh.set('file',asset.name)
    hand=w.find(".//body[@name='l1_body_link0']")
    hip=c.BASE@l.static(ET.parse(l.URDF).find("joint[@name='l1_lift_joint']"))
    pos=c.CENTRE + yaw@[-.006,-.086,.68768+c.LIFT+.356]
    head=np.linalg.inv(hip)@l.cam_at(pos,[3.2,-2.43,1.12])
    for el in hand.findall("camera"): el.attrib.update(l.xf(head))
    for el in hand.findall("geom"):
        name=el.get('name','')
        if name.startswith('l1_camera_'):
            el.attrib.update(l.xf(np.linalg.inv(hip)@l.pose(pos+yaw@([0,.072,-.032] if name.endswith('bracket') else [0,.053,.011]),yaw)))
        elif name.startswith(('l1_femto_','l1_lens_')):
            offset=([0,0,.021] if name.endswith('shell') else [0,0,.0008] if name.endswith('front') else [[-.038,-.013,.023,.041][int(name[-1])],0,0])
            el.attrib.update(l.xf(head@l.pose(offset,np.eye(3))))
    doc.write(out/'scene.xml', encoding='utf-8')
    return mj.MjModel.from_xml_path(str(out/'scene.xml'))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--reduced',action='store_true',help='Local diagnostic only, remove other kitchen assets')
    a=p.parse_args()
    out=a.output; out.mkdir(parents=True,exist_ok=False)
    m=scene(a.source,out,a.reduced)
    d=mj.MjData(m);ik=mj.MjData(m)
    assert m.nu==16 and m.neq==2
    d.qpos[:9]=[*l.LEFT,.022,-.022]
    d.qpos[9:18]=[.5,1.96,-1.20,1.40,1,.1,-.75,.014,-.014]
    d.ctrl[[7,15]]=[.022,.014]
    mj.mj_forward(m,d)
    site=m.site('fyp_tcp').id
    handle=m.geom('sink_island_group_handle_main').id
    hinge=m.joint('sink_island_group_handle_joint')
    anchor=d.xanchor[hinge.id].copy()
    direction=d.xaxis[hinge.id].copy()
    lever=d.geom_xpos[handle]-anchor-.070*d.geom_xmat[handle].reshape(3,3)[:,1]
    angles=m.jnt_range[9:16]
    G=np.array([[0.,1.,0.],[0.,0.,-1.],[-1.,0.,0.]])
    q=d.qpos[9:16].copy()
    Jp=np.zeros((3,m.nv)); Jr=np.zeros_like(Jp)
    def solve(q,theta,gap):
        pos=anchor+Rot.from_rotvec(direction*theta).apply(lever)+[0,gap,1.45*gap]
        R=Rot.from_rotvec([.65-.40*theta,0,0]).as_matrix()@G
        for _ in range(15):
            ik.qpos[9:16]=q
            mj.mj_kinematics(m,ik);mj.mj_comPos(m,ik);mj.mj_jacSite(m,ik,Jp,Jr,site)
            err=np.r_[pos-ik.site_xpos[site],.2*Rot.from_matrix(R@ik.site_xmat[site].reshape(3,3).T).as_rotvec()]
            if np.linalg.norm(err)<1e-6:break
            J=np.vstack((Jp[:,9:16],.2*Jr[:,9:16]))
            dq=J.T@np.linalg.solve(J@J.T+.00002*np.eye(6),err)
            q=np.clip(q+dq,angles[:,0]+.006,angles[:,1]-.006)
        return q,pos,float(np.linalg.norm(err))
    q,_,_=solve(q,0,.040);d.qpos[9:16]=q
    mj.mj_forward(m,d)
    np.savez(out/'init_state.npz',qpos=d.qpos,qvel=d.qvel,ctrl=d.ctrl)
    kp=np.array([460,460,280,350,95,90,80])
    kd=np.array([28,28,12,14,1.8,1.65,1.65])
    speeds=np.zeros(18)
    prev=[0,.040,.014];rows=[];frames=[];controls=[];others=set()
    fids={m.geom('l1_right_'+s+'_finger_collision').id for s in ('right','left')}
    for phase,sec,theta,gap,jaw in [('approach',4.5,0,0,.014),('pinch',.6,0,0,.0),('lift',26.,.505,0,.0),('hold_on',1.,.505,0,.0),('lower',30.,.0,0,.0),('settle',.75,0,0,.0),('hold_off',1.,0,0,.0),('release',.6,0,0,.014),('withdraw',4.5,0,.040,.014)]:
        n=round(sec/.01)
        for k in range(n):
            w=(k+1)/n;w=w*w*(3-2*w)
            target=(1-w)*np.array(prev)+w*np.array([theta,gap,jaw])
            qnew,pos,res=solve(q,*target[:2])
            hit=set()
            for i in range(10):
                desired=q+(qnew-q)*(i+1)/10
                d.ctrl[:7]=np.clip(kp*(l.LEFT-d.qpos[:7])-kd*d.qvel[:7]+d.qfrc_bias[:7],*m.actuator_ctrlrange[:7].T)
                d.ctrl[8:15]=np.clip(kp*(desired-d.qpos[9:16])+kd*((qnew-q)*100-d.qvel[9:16])+d.qfrc_bias[9:16],*m.actuator_ctrlrange[8:15].T)
                d.ctrl[15]=target[2]
                if len(controls)%50==0:frames.append(d.qpos.copy())
                controls.append(d.ctrl.copy())
                mj.mj_step(m,d)
                speeds=np.maximum(speeds,abs(d.qvel[:18]))
                for contact in d.contact:
                    u,v=contact.geom
                    if v==handle:u,v=v,u
                    if u==handle and v in fids:hit.add(int(v))
                    else:
                        names=(m.geom(u).name,m.geom(v).name)
                        if any(s.startswith('l1_') for s in names):others.add(names)
            q=qnew
            rows.append(dict(phase=phase,t=float(d.time),angle=float(d.qpos[hinge.qposadr[0]]),finger_hits=len(hit),tracking_error=float(np.linalg.norm(pos-d.site_xpos[site])),ik_error=res))
        print(phase,rows[-1],list(others)[:5],flush=True)
        prev=[theta,gap,jaw]
    high=min(r['angle'] for r in rows if r['phase']=='hold_on')
    low=max(abs(r['angle']) for r in rows if r['phase'] in ('hold_off','withdraw'))
    hits=[sum(bool(r['finger_hits']) for r in rows if r['phase']==p) for p in ('lift','lower')]
    result=dict(max_abs_velocity=speeds.tolist(),fixed_other_joints=len(json.loads((out/"fixed_joints.json").read_text())),method='L1 fixed station, known handle arc, IK plus PD torque and physical contact',reduced_fixture=a.reduced,center=c.CENTRE.tolist(),lift=c.LIFT,open_min=high,closed_abs_max=low,contact_samples=hits,other_robot_contacts=sorted(others),peak_ik_error=max(r['ik_error'] for r in rows),success=bool(high>.4 and low<.10 and min(hits)>0))
    np.savez_compressed(out/'trajectory.npz',qpos=frames,dt=.05)
    np.savez_compressed(out/'actuation.npz',ctrl=controls,dt=.001)
    (out/'trace.json').write_text(json.dumps(rows))
    (out/'result.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)

if __name__=='__main__':main()

