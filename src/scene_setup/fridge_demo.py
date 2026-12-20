"""Contact-only Panda open/close test in an exported RoboCasa U-shaped kitchen.

The legacy fridge in the kitchen is a single collision box. Replace it with a
same-footprint two-door approximation, one passive leaf and one fixed leaf.
Only the seven arm motors and the two finger motors receive control signals.
"""
import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


def numbers(values):
    return " ".join(f"{v:.8g}" for v in values)


def turn_z(angle):
    return Rotation.from_rotvec([0, 0, angle]).as_matrix()


def make_model(source, dest):
    xml = ET.parse(source)
    world = xml.getroot().find("worldbody")
    fridge = next(b for b in world.findall("body") if b.get("name","").startswith("fridge_")
                  and "housing" not in b.get("name") and "cab" not in b.get("name")
                  and any(g.get("type") == "mesh" for g in b.findall("geom")))
    block = next(g for g in fridge.findall("geom") if g.get("type") == "box")
    width, depth, height = np.fromstring(block.get("size"), sep=" ")
    cx, cy, cz = np.fromstring(block.get("pos","0 0 0"), sep=" ")
    front = cy - depth
    for g in list(fridge.findall("geom")):
        fridge.remove(g)
    def box(body, name, pos, size, color, **kwargs):
        ET.SubElement(body, "geom", name=name, type="box", pos=numbers(pos), size=numbers(size),
                      group="1", rgba=color, **kwargs)
    steel = ".53 .6 .64 1"
    white = ".83 .88 .89 1"
    dark = ".13 .17 .18 1"
    # Leave an actual cavity behind the door for inspection.
    box(fridge,"fyp_fridge_back",(cx,cy+depth-.025,cz),(width-.015,.02,height-.015),white)
    for side in [-1,1]:
        box(fridge,"fyp_fridge_wall_"+str(side),(cx+side*(width-.025),cy+.025,cz),
            (.015,depth-.045,height-.015),steel)
    for i,z in enumerate([-.95,-.4,.08,.5,.96]):
        box(fridge,"fyp_fridge_shelf_"+str(i),(cx,cy+.035,cz+height*z),
            (width-.045,depth-.065,.012),white)
    box(fridge,"fyp_fixed_fridge_leaf",(cx+width/2,front-.02,cz),(width/2-.012,.021,height-.02),steel)
    box(fridge,"fyp_fixed_fridge_handle",(cx+.06,front-.083,cz+.07),(.012,.012,.122),dark)
    hinge = np.array([cx-width+.017,front-.024,cz])
    door = ET.SubElement(fridge,"body",name="fyp_fridge_leaf",pos=numbers(hinge))
    ET.SubElement(door,"joint",name="fyp_fridge_hinge",type="hinge",axis="0 0 -1",limited="true",
                  range="0 1.46",damping=".30",frictionloss=".06",armature=".004")
    box(door,"fyp_leaf_front",((width-.035)/2,0,0),((width-.035)/2,.018,height-.023),steel,mass="2.5")
    handle_x = width-.09
    for s in [-1,1]:
        box(door,"fyp_handle_mount_"+str(s),(handle_x,-.054,.07+.122*s),(.012,.036,.012),dark,mass=".02")
    handle_offset = np.array([handle_x,-.09,.07])
    box(door,"fyp_fridge_handle",handle_offset,(.011,.011,.122),dark,
        mass=".08",friction="1.6 .02 .001")
    ET.SubElement(door,"site",name="fyp_handle_center",pos=numbers(handle_offset),size=".003",rgba="0 0 0 0")
    fpos = np.fromstring(fridge.get("pos"),sep=" ")
    quat = np.fromstring(fridge.get("quat","1 0 0 0"),sep=" ")
    rot = Rotation.from_quat(quat[[1,2,3,0]]).as_matrix()
    base = world.find("body[@name='robot0_base']")
    stand = fpos + rot @ [cx+.19, front-.64,0]
    base.set("pos",numbers([*stand[:2],0]))
    bquat=Rotation.from_matrix(rot @ turn_z(np.pi/2)).as_quat()
    base.set("quat",numbers(bquat[[3,0,1,2]]))
    # Make the four chassis joints structurally fixed in this compiled variant.
    mobile=base.find(".//body[@name='mobilebase0_base']")
    joints={j.get("name") for j in mobile.iter("joint") if j.get("name","").startswith("mobilebase0_")}
    for p in mobile.iter("body"):
        for j in p.findall("joint"):
            if j.get("name") in joints: p.remove(j)
    for tag in ("actuator","equality","sensor"):
        block=xml.getroot().find(tag)
        if block is not None:
            for item in list(block):
                if any(v in joints for v in item.attrib.values()): block.remove(item)
    # Place a dedicated overview camera opposite the work surface.
    target = fpos + rot @ [cx,front-.2,cz+.08]
    camera = target + rot @ [.88,-1.9,.63]
    camera_z = camera-target
    camera_z /= np.linalg.norm(camera_z)
    camera_x = np.cross([0,0,1],camera_z); camera_x/=np.linalg.norm(camera_x)
    camera_y = np.cross(camera_z,camera_x)
    ET.SubElement(world,"camera",name="fyp_fridge_camera",pos=numbers(camera),
                  xyaxes=numbers(np.r_[camera_x,camera_y]),fovy="57")
    xml.write(dest,encoding="unicode")
    return rot, fpos + rot @ hinge, handle_offset


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("source",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--video",action="store_true")
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    scene=args.output/"fridge_scene.xml"
    rot,hinge,offset=make_model(args.source,scene)
    m=mj.MjModel.from_xml_path(str(scene))
    d=mj.MjData(m)
    ik=mj.MjData(m)
    arm=[m.joint("robot0_joint"+str(j)) for j in range(1,8)]
    q=np.array([j.qposadr.item() for j in arm])
    v=np.array([j.dofadr.item() for j in arm])
    arm_u=[m.actuator("robot0_torq_j"+str(j)).id for j in range(1,8)]
    fingers=[m.actuator("gripper0_right_gripper_finger_joint"+str(j)).id for j in [1,2]]
    grip=m.site("gripper0_right_grip_site").id
    handle=m.geom("fyp_fridge_handle").id
    angle=m.joint("fyp_fridge_hinge").qposadr.item()
    gripper_geoms={i for i in range(m.ngeom) if (m.geom(i).name or "").startswith("gripper0_right_")}
    d.qpos[q]=[0,-.65,0,-2.1,0,1.65,.72]
    for j,opening in [(1,.036),(2,-.036)]:
        d.qpos[m.joint("gripper0_right_finger_joint"+str(j)).qposadr.item()]=opening
    mj.mj_forward(m,d)
    start=d.site_xpos[grip].copy()
    target_q=d.qpos[q].copy()
    jac_pos=np.zeros((3,m.nv)); jac_rot=np.zeros_like(jac_pos)
    ranges=m.jnt_range[[j.id for j in arm]]
    rest_q=target_q.copy()
    baseline_angle=float(d.qpos[angle])
    timeseries=[]
    renderer=mj.Renderer(m,360,640) if args.video else None
    writer=imageio.get_writer(args.output/"rollout.mp4",fps=20) if args.video else None
    # Skip far-room decor from the exterior camera if it blocks the fixed camera.
    render_opts=mj.MjvOption(); render_opts.geomgroup[0]=0; render_opts.sitegroup[:]=0
    def handle_pose(a, stand_off):
        frame=rot @ turn_z(-a)
        tip=hinge + frame @ (offset+[0,-stand_off,0])
        axes=frame @ np.array([[1,0,0],[0,0,1],[0,-1,0]])
        return tip,axes
    stages=[("approach",1.8,0,.105,.037),("align",1.2,0,0,.037),("grasp",.8,0,0,0.),
            ("pull",2.8,.93,0,0.),("hold_open",.45,.93,0,0.),
            ("close",3.1,0,0,0.),("hold_closed",.5,0,0,0.),("release",.65,0,.015,.037),
            ("withdraw",1.0,0,.12,.037)]
    prev_angle=0.; prev_gap=.105; prev_open=.037; next_frame=0.; step_period=10
    for stage,seconds,end_angle,gap,opening in stages:
        steps=max(1,round(seconds/m.opt.timestep/step_period))
        for k in range(steps):
            t=(k+1)/steps; w=t*t*(3-2*t)
            a=prev_angle*(1-w)+end_angle*w
            tip,axes=handle_pose(a,prev_gap*(1-w)+gap*w)
            if stage=="approach": tip=(1-w)*start+w*tip
            ik.qpos[:]=d.qpos
            ik.qpos[q]=target_q
            for _ in range(8):
                mj.mj_kinematics(m,ik); mj.mj_comPos(m,ik)
                mj.mj_jacSite(m,ik,jac_pos,jac_rot,grip)
                err=np.r_[tip-ik.site_xpos[grip], .45*Rotation.from_matrix(axes@ik.site_xmat[grip].reshape(3,3).T).as_rotvec()]
                J=np.vstack([jac_pos[:,v],.45*jac_rot[:,v]])
                pinv=J.T@np.linalg.solve(J@J.T+.0012*np.eye(6),np.eye(6))
                delta=pinv@err+.025*(np.eye(7)-pinv@J)@(rest_q-ik.qpos[q])
                ik.qpos[q]=np.clip(ik.qpos[q]+np.clip(delta,-.10,.10),ranges[:,0]+.006,ranges[:,1]-.006)
            target_q=ik.qpos[q].copy()
            distance=float(np.linalg.norm(tip-d.site_xpos[grip])); contact=False
            finger_signal=prev_open*(1-w)+opening*w
            for _ in range(step_period):
                torque=np.array([420,460,380,370,145,145,95])*(target_q-d.qpos[q])-np.array([65,63,55,50,16,15,12])*d.qvel[v]+d.qfrc_bias[v]
                d.ctrl[arm_u]=np.clip(torque,m.actuator_ctrlrange[arm_u,0],m.actuator_ctrlrange[arm_u,1])
                d.ctrl[fingers]=[finger_signal,-finger_signal]
                mj.mj_step(m,d)
                contact|=any((c.geom1==handle and c.geom2 in gripper_geoms) or
                             (c.geom2==handle and c.geom1 in gripper_geoms) for c in d.contact)
            timeseries.append([stage,d.time,d.qpos[angle],distance,int(contact)])
            if writer and d.time + 1e-8 >= next_frame:
                renderer.update_scene(d,camera="fyp_fridge_camera",scene_option=render_opts)
                writer.append_data(renderer.render())
                next_frame+=.05
        print(stage,round(float(d.qpos[angle]),4),round(distance,4),flush=True)
        prev_angle=end_angle;prev_gap=gap;prev_open=opening
    if writer: writer.close(); renderer.close()
    with (args.output/"contacts.csv").open("w",newline="") as f:
        csv.writer(f).writerows([["stage","sim_seconds","hinge_rad","tracking_error_m","handle_contact"],*timeseries])
    opened=[r[2] for r in timeseries if r[0]=="hold_open"]
    closed=[r[2] for r in timeseries if r[0]=="withdraw"]
    result={"initial_angle_rad":baseline_angle,"min_held_open_rad":float(min(opened)),
            "max_withdrawn_angle_rad":float(max(closed)),"final_angle_rad":float(d.qpos[angle]),
            "opening_handle_contact_samples":sum(r[4] for r in timeseries if r[0]=="pull"),
            "closing_handle_contact_samples":sum(r[4] for r in timeseries if r[0]=="close"),
            "open_pass":bool(min(opened)>.70),"close_angle_pass":bool(max(closed)<.10),
            "base_joints_present":[m.joint(i).name for i in range(m.njnt) if m.joint(i).name.startswith("mobilebase0_")],
            "controller":"privileged geometric arc + damped IK + arm torque PD and physical finger contacts",
            "source_scene":str(args.source),"custom_fixture":"two-leaf proxy replacing static fridge geometry"}
    result["success"]=bool(result["open_pass"] and result["close_angle_pass"] and
                           result["opening_handle_contact_samples"] and result["closing_handle_contact_samples"])
    (args.output/"result.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
