"""Close the fingers around the original lever and operate it by contact only."""
import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import imageio.v2 as iio
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


def nums(v):
    return " ".join(f"{n:.9g}" for n in v)


def bind_station(source, dest):
    xml=ET.parse(source)
    world=xml.getroot().find("worldbody")
    sink=world.find("body[@name='sink_island_group_main']")
    p=np.fromstring(sink.get("pos"),sep=" ")
    R=Rotation.from_quat(np.roll(np.fromstring(sink.get("quat"),sep=" "),-1)).as_matrix()
    robot=world.find("body[@name='robot0_base']")
    mount=p+R@[.04,-.50,0]
    robot.set("pos",nums([*mount[:2],0]))
    r=Rotation.from_matrix(R@Rotation.from_rotvec([0,0,np.pi/2]).as_matrix()).as_quat()
    robot.set("quat",nums(np.roll(r,1)))
    joints=set()
    for body in robot.iter("body"):
        for j in body.findall("joint"):
            if j.get("name","").startswith("mobilebase0_"):
                joints.add(j.get("name")); body.remove(j)
    for section in ("equality","actuator","sensor"):
        section=xml.getroot().find(section)
        if section is not None:
            for item in list(section):
                if any(a in joints for a in item.attrib.values()): section.remove(item)
    look=p+R@[0,.10,.10]
    pos=look+R@[.80,-.72,.52]
    z=pos-look;z/=np.linalg.norm(z)
    x=np.cross([0,0,1],z);x/=np.linalg.norm(x)
    ET.SubElement(world,"camera",name="fyp_faucet_camera",pos=nums(pos),xyaxes=nums(np.r_[x,np.cross(z,x)]),fovy="48")
    xml.write(dest,encoding="unicode")
    return R


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path);ap.add_argument("output",type=Path)
    ap.add_argument("--video",action="store_true")
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    path=a.output/"scene.xml"; R=bind_station(a.source,path)
    m=mj.MjModel.from_xml_path(str(path));d=mj.MjData(m);ik=mj.MjData(m)
    arm=[m.joint("robot0_joint"+str(i)) for i in range(1,8)]
    q=np.array([x.qposadr.item() for x in arm]);v=np.array([x.dofadr.item() for x in arm])
    lim=m.jnt_range[[j.id for j in arm]]
    motors=[m.actuator("robot0_torq_j"+str(i)).id for i in range(1,8)]
    jaws=[m.actuator("gripper0_right_gripper_finger_joint"+str(i)).id for i in (1,2)]
    site=m.site("gripper0_right_grip_site").id; water=m.site("sink_island_group_water").id
    hinge=m.joint("sink_island_group_handle_joint"); qa=hinge.qposadr.item()
    handle=m.geom("sink_island_group_handle_main").id
    fingers={i for i in range(m.ngeom) if "finger" in (m.geom(i).name or "")}
    d.qpos[q]=[0,-.64,0,-2.12,0,1.55,.68]
    for j,s in ((1,.037),(2,-.037)):
        d.qpos[m.joint("gripper0_right_finger_joint"+str(j)).qposadr.item()]=s
    mj.mj_forward(m,d);start=d.site_xpos[site].copy();target_q=d.qpos[q].copy();rest_q=target_q.copy()
    anchor=d.xanchor[hinge.id].copy();axis=d.xaxis[hinge.id].copy()
    tip=d.geom_xpos[handle]-d.geom_xmat[handle].reshape(3,3)[:,1]*.062
    lever_vector=tip-anchor
    Jp=np.zeros((3,m.nv));Jr=np.zeros_like(Jp)
    renderer=mj.Renderer(m,368,640) if a.video else None
    writer=iio.get_writer(a.output/"rollout.mp4",fps=20) if a.video else None
    opts=mj.MjvOption();opts.geomgroup[0]=0;opts.sitegroup[:]=0
    m.site_group[water]=5;opts.sitegroup[5]=1
    rows=[];t_frame=0.;prev=(0,.115,.037)
    stages=[("approach",2.,0,.115,.037),("align",1.3,0,0,.037),("grasp",1.,0,0,0),
            ("lift",2.2,.58,0,0),("hold_on",.5,.58,0,0),("lower",2.2,0,0,0),
            ("hold_off",.5,0,0,0),("release",.5,0,0,.037),("withdraw",1.1,0,.13,.037)]
    for phase,sec,angle,gap,opening in stages:
        n=round(sec/m.opt.timestep/10)
        for k in range(n):
            t=(k+1)/n;w=t*t*(3-2*t)
            theta,above,jaw=(1-w)*np.array(prev)+w*np.array([angle,gap,opening])
            sweep=Rotation.from_rotvec(axis*theta).as_matrix()
            aim=anchor+sweep@lever_vector+R@[0,0,above]
            frame=R@Rotation.from_rotvec([.56,0,0]).as_matrix()@np.diag([1.,-1.,-1.])
            if phase=="approach": aim=(1-w)*start+w*aim
            ik.qpos[:]=d.qpos;ik.qpos[q]=target_q
            for _ in range(8):
                mj.mj_kinematics(m,ik);mj.mj_comPos(m,ik);mj.mj_jacSite(m,ik,Jp,Jr,site)
                err=np.r_[aim-ik.site_xpos[site],.42*Rotation.from_matrix(frame@ik.site_xmat[site].reshape(3,3).T).as_rotvec()]
                J=np.vstack([Jp[:,v],.42*Jr[:,v]])
                P=J.T@np.linalg.solve(J@J.T+.0012*np.eye(6),np.eye(6))
                dq=P@err+.015*(np.eye(7)-P@J)@(rest_q-ik.qpos[q])
                ik.qpos[q]=np.clip(ik.qpos[q]+np.clip(dq,-.1,.1),lim[:,0]+.005,lim[:,1]-.005)
            target_q=ik.qpos[q].copy();contact=False
            for _ in range(10):
                u=np.array([420,460,380,370,145,145,95])*(target_q-d.qpos[q])-np.array([65,63,55,50,16,15,12])*d.qvel[v]+d.qfrc_bias[v]
                d.ctrl[motors]=np.clip(u,m.actuator_ctrlrange[motors,0],m.actuator_ctrlrange[motors,1])
                d.ctrl[jaws]=[jaw,-jaw]
                mj.mj_step(m,d)
                contact|=any((c.geom1==handle and c.geom2 in fingers) or (c.geom2==handle and c.geom1 in fingers) for c in d.contact)
            meas=float(d.qpos[qa]);on=.40<(meas%(2*np.pi))<np.pi
            e=float(np.linalg.norm(d.site_xpos[site]-aim))
            rows.append([phase,d.time,meas,int(on),int(contact),e])
            if writer and d.time+1e-8>=t_frame:
                m.site_rgba[water,3]=.5 if on else 0.
                renderer.update_scene(d,camera="fyp_faucet_camera",scene_option=opts)
                rgb=renderer.render().copy()
                cv2.rectangle(rgb,(8,8),(352,39),(24,29,33),-1)
                cv2.putText(rgb,f"Faucet {'ON' if on else 'OFF'}   {meas:.3f} rad", (17,31),cv2.FONT_HERSHEY_SIMPLEX,.72,(235,241,243),1,cv2.LINE_AA)
                writer.append_data(rgb);t_frame+=.05
        print(phase,round(meas,5),round(e,4),flush=True)
        prev=(angle,gap,opening)
    if writer:writer.close();renderer.close()
    with (a.output/"trace.csv").open("w",newline="") as f:
        csv.writer(f).writerows([["stage","sim_s","faucet_rad","water_on","lever_finger_contact","tracking_error_m"],*rows])
    result=dict(open_hold_min_rad=min(r[2] for r in rows if r[0]=="hold_on"),
                closed_withdraw_max_rad=max(r[2] for r in rows if r[0]=="withdraw"),
                final_rad=rows[-1][2],opening_contact_samples=sum(r[4] for r in rows if r[0]=="lift"),
                closing_contact_samples=sum(r[4] for r in rows if r[0]=="lower"),
                fixed_base_dofs=sum(j.name.startswith("mobilebase0_") for j in (m.joint(i) for i in range(m.njnt))),
                method="fixed-base Panda, ground-truth handle arc, damped IK, torque PD, finger contacts")
    result["success"]=bool(all(r[3] for r in rows if r[0]=="hold_on") and
                           not any(r[3] for r in rows if r[0]=="withdraw") and
                           result["opening_contact_samples"] and result["closing_contact_samples"])
    (a.output/"result.json").write_text(json.dumps(result,indent=2));print(result,flush=True)


if __name__=="__main__":
    main()
