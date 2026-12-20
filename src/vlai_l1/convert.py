"""Translate the manufacturer's L1 URDF to MJCF without an intermediate ROS installation."""
from layout import *
from hashlib import sha256

def attach(r):
    tree=ET.parse(URDF)
    links={x.get('name'):x for x in tree.findall('link')}
    r.set('model','VLAI L1 | RoboCasa')
    r.find('option').attrib.update(timestep='0.001',integrator='implicitfast',cone='elliptic',impratio='10',noslip_iterations='3')
    asset=r.find('asset')
    base=ET.Element('body',name='l1_base_link',**xf(BASE))
    r.find('worldbody').insert(0,base)
    body={'l1_base_link':base}
    world={'l1_base_link':BASE}
    contact=ET.SubElement(r,'contact')
    eq=ET.SubElement(r,'equality')
    actuators=ET.SubElement(r,'actuator')
    files=set()
    for j in tree.findall('joint'):
        name=j.get('name')
        parent=j.find('parent').get('link')
        child=j.find('child').get('link')
        t=static(j)
        world[child]=world[parent]@t
        b=body[child]=ET.SubElement(body[parent],'body',name=child,**xf(t))
        link=links[child]
        if j.get('type')!='fixed' and 'wheel' not in name and 'lift' not in name:
            limit=j.find('limit')
            finger='finger' in child
            n=int(name[-1])
            ET.SubElement(b,'joint',name=name,type='slide' if finger else 'hinge',axis=j.find('axis').get('xyz'),
                range=limit.get('lower')+' '+limit.get('upper'),limited='true',damping='3' if finger else '.18',
                armature='.015' if finger else ('.012' if n<=4 else '.0025'))
            if not finger:
                cap=limit.get('effort')
                ET.SubElement(actuators,'motor',name=name[3:]+'_ctrl',joint=name,ctrlrange='-'+cap+' '+cap,
                    ctrllimited='true',forcelimited='true',forcerange='-'+cap+' '+cap)
            elif n==1:
                ET.SubElement(actuators,'position',name=name[3:].replace('finger_joint1','finger1')+'_ctrl',
                   joint=name,kp='4800',kv='36',ctrllimited='true',ctrlrange='0 .044',forcelimited='true',forcerange='-3 3')
            else:
                mimic=j.find('mimic')
                assert float(mimic.get('multiplier'))==-1
                ET.SubElement(eq,'joint',joint1=name,joint2=mimic.get('joint'),polycoef='0 -1 0 0 0',
                             solref='.002 1',solimp='.999 .9999 .00001')
        inert=link.find('inertial')
        if inert is not None:
            a=inert.find('inertia')
            assert np.allclose(origin(inert)[:3,:3],np.eye(3))
            ET.SubElement(b,'inertial',pos=inert.find('origin').get('xyz'),mass=inert.find('mass').get('value'),
                 fullinertia=' '.join(a.get(k) for k in ['ixx','iyy','izz','ixy','ixz','iyz']))
        for kind in ['visual','collision']:
            node=link.find(kind)
            if node is None:continue
            path=PKG/node.find('geometry/mesh').get('filename').removeprefix('package://l1_description/')
            if path.stem not in files:
                ET.SubElement(asset,'mesh',name=path.stem,file=path.as_posix())
                files.add(path.stem)
            spec=dict(name=child+'_'+kind,type='mesh',mesh=path.stem,**xf(origin(node)))
            if kind=='visual':
                # Black enclosure finish as in team photos. CAD visual was unpainted.
                shade='.115 .125 .145 1'
                if 'finger' in child:shade='.34 .36 .385 1'
                elif 'wheel' in child:shade='.055 .058 .065 1'
                elif child.endswith(('link4','link6','link7','hand')):shade='.22 .235 .26 1'
                ET.SubElement(b,'geom',**spec,group='2',rgba=shade,contype='0',conaffinity='0')
            else:
                kw=dict(group='3',priority='1',solref='.004 1',friction='1 .005 .0002')
                if 'finger' in child:
                    kw.update(condim='4',friction='1.3 .008 .0002',solimp='.97 .999 .0002')
                ET.SubElement(b,'geom',**spec,**kw)
    assert len(files)==21 and len(body)==27 and len(actuators)==16
    # Overlap across the fixed shoulder and co-centred universal wrist housings
    # is a convex hull artefact. No kitchen or finger pairs are disabled.
    for side in ('left','right'):
        ET.SubElement(contact,'exclude',body1='l1_body_link0',body2=f'l1_{side}_link1')
        ET.SubElement(contact,'exclude',body1=f'l1_{side}_link5',body2=f'l1_{side}_link7')
    hand=body['l1_right_hand']
    ET.SubElement(hand,'site',name='fyp_tcp',size='.001',rgba='0 0 0 0',**xf(TCP))
    # CAD has a housing. Optical centre and intrinsics are estimates.
    ET.SubElement(hand,'camera',name='fyp_d405_wrist',pos=WRIST_POS,xyaxes=WRIST_AXES,fovy='58',resolution='1280 720')
    torso=body['l1_body_link0']
    inv=np.linalg.inv(world['l1_body_link0'])
    hp=CENTRE+[-.006,-.086,.68768+LIFT+.356]
    head=inv@cam_at(hp,[2.735,-2.085,.991])
    for cam,fov,res in [('fyp_femto_bolt_rgb','51','1280 720'),('fyp_femto_bolt_nfov','65','640 576')]:
        ET.SubElement(torso,'camera',name=cam,fovy=fov,resolution=res,**xf(head))
    def decor(name,xfm,size,color,kind='box'):
        ET.SubElement(torso,'geom',name=name,type=kind,size=size,group='2',contype='0',conaffinity='0',mass='0',
                      rgba=color,**xf(xfm))
    decor('l1_camera_bracket',inv@pose(hp+[0,.072,-.032],np.eye(3)),'.018 .021 .054','.10 .105 .13 1')
    decor('l1_camera_arm',inv@pose(hp+[0,.053,.011],np.eye(3)),'.015 .034 .012','.14 .15 .17 1')
    decor('l1_femto_shell',head@pose([0,0,.021],np.eye(3)),'.0576 .020 .020','.81 .8 .75 1')
    decor('l1_femto_front',head@pose([0,0,.0008],np.eye(3)),'.055 .018 .0004','.04 .047 .056 1')
    for i,x in enumerate([-.038,-.013,.023,.041]):
        decor('l1_lens_'+str(i),head@pose([x,0,0],np.eye(3)),'.006 .00065','.16 .2 .24 1','cylinder')
    return r

def add_rig(source,out):
    import mujoco as mj
    doc=ET.parse(source/'scene.xml')
    r=doc.getroot()
    for k in ['sensor','actuator','equality']: r.remove(r.find(k))
    world=r.find('worldbody')
    for n in ['left_eef_target','right_eef_target','robot0_base']:
        b=world.find(f"body[@name='{n}']")
        if b is not None:world.remove(b)
    for c in list(world.findall('camera')):
        if c.get('name','').startswith('robot0_'):world.remove(c)
    assets=r.find('asset')
    for node in list(assets):
        if node.get('name','').startswith(('robot0_','mobilebase0_','gripper0_')):assets.remove(node)
    ET.SubElement(r.find('visual'),'global',offwidth='1280',offheight='720')
    attach(r)
    assert len(r.findall('.//camera'))==3
    doc.write(out/'scene.xml',encoding='utf-8')
    m=mj.MjModel.from_xml_path(str(out/'scene.xml'))
    assert m.nu==16 and m.neq==2 and m.joint(18).name.startswith('stovetop')
    return m

