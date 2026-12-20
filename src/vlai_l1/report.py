"""Offline L1 evidence checks. Use python report.py EVIDENCE_DIR."""
from pathlib import Path
import numpy as np
import xml.etree.ElementTree as ET
from audit import read, digest, audit
from layout import HERE, URDF, REV, PKG, TCP, WRIST_POS
import json,sys
def inspect(run):
    a=audit(run)
    result=read(run/'result.json')
    assert result['vlai_rev']==REV and result['urdf_sha256']==digest(URDF.read_bytes())
    for k,v in result['source'].items():
        assert digest((HERE/k).read_bytes())==v,k
    vendor=ET.parse(URDF)
    scene=ET.parse(run/'scene.xml')
    world=scene.find('worldbody')
    assert world.find(".//body[@name='robot0_base']") is None
    assert not any(j.get('name','').startswith(('openarm_','robot0_','mobilebase0_','gripper0_')) for j in world.iter())
    assert all(world.find(f".//body[@name='{link.get('name')}']") is not None for link in vendor.findall('link'))
    meshes=scene.findall("./asset/mesh")
    assert {m.get("name") for m in meshes if m.get("name").startswith('l1_')}=={x.stem for x in (PKG/'meshes').glob("*.STL")}
    assert len(world.findall('.//camera'))==3
    for cam in ['fyp_femto_bolt_rgb','fyp_femto_bolt_nfov']:
        assert world.find(f".//body[@name='l1_body_link0']/camera[@name='{cam}']") is not None
    assert world.find(".//body[@name='l1_right_hand']/camera[@name='fyp_d405_wrist']").get('pos')==WRIST_POS
    assert np.allclose(np.fromstring(world.find(".//site[@name='fyp_tcp']").get('pos'),sep=' '), TCP[:3,3])
    eq=scene.find('equality')
    assert len(eq)==2 and all(e.tag=='joint' and 'finger_joint2' in e.get('joint1') and e.get('polycoef')=='0 -1 0 0 0' for e in eq)
    assert len(scene.find('actuator'))==16
    ctrl=np.load(run/'actuation.npz')['ctrl']
    assert ctrl.shape==(a['frames']*50,16)
    for k,e in enumerate(scene.find('actuator')):
        assert e.get('joint').startswith('l1_')
        low,high=map(float,e.get('ctrlrange').split())
        assert ctrl[:,k].min()>=low and ctrl[:,k].max()<=high
    poses=np.load(run/'trajectory.npz')['qpos']
    assert np.array_equal(poses[0],np.load(run/'head/qpos.npy'))
    assert np.ptp(poses[:,9]) > .1
    bad=[]
    for i,j in enumerate(world.findall('.//joint')[:18]):
        orig=vendor.find(f"joint[@name='{j.get('name')}']")
        assert np.allclose(np.fromstring(j.get('axis'),sep=' '),np.fromstring(orig.find('axis').get('xyz'),sep=' '))
        low,high=map(float,j.get('range').split())
        assert np.allclose([low,high],[float(orig.find('limit').get(x)) for x in ['lower','upper']])
        assert poses[:,i].min()>=low-1e-4 and poses[:,i].max()<=high+1e-4
        if result['max_qvel'][i]>float(orig.find('limit').get('velocity')):
            bad.append(j.get('name'))
    t=read(run/'trace.json')
    def shift(row):return float(1000*np.linalg.norm(np.subtract(row['cup'][:2],result['cup_start'][:2])))
    h=read(run/'head/gate.json')
    blank=read(run/'head/blank_gate.json')
    assert blank['blank'] and not blank['allowed']
    w=None
    if result['mode']=='dual':
        w=read(run/'wrist/gate.json')
        assert w['prior_rgb_sha256']==h['rgb_sha256']
        assert np.array_equal(poses[round(w['time']*20)],np.load(run/'wrist/qpos.npy'))
    a.update(case=run.name,style=result['style'],bias_mm=result['head_x_bias_mm'],blank_rejected=True,
        head_score=h['score'],peak_close_xy_mm=max(shift(row) for row in t if row['phase']=='close'),
        final_xy_mm=shift(t[-1]),support=result['support'],head_inliers=h['rim_inliers'],
        wrist_inliers=w['rim_inliers'] if w else None, arm_velocity_exceeds=bad,other_contacts=result['other_robot_contacts'],
        left_drift_rad=float(abs(poses[:,:7]-poses[0,:7]).max()),
        max_right_j1_j6_rad_s=max(result['max_qvel'][9:15]))
    return a
if __name__=='__main__':
    base=Path(sys.argv[1])
    runs=[x.parent for x in sorted((base/'runs').glob('*/*/result.json'))]
    assert runs
    out=[]
    for r in runs:
        a=inspect(r)
        a['path']=r.relative_to(base).as_posix()
        if a['mode']=='dual':
            matches=[z for z in runs if z.name==r.name.replace('dual','head')]
            a['paired']=bool(matches)
            if matches:
                assert len(matches)==1
                ref=matches[0]
                assert read(ref/'head/gate.json')==read(r/'head/gate.json')
                assert np.allclose(np.load(r/'trajectory.npz')['qpos'][:208],np.load(ref/'trajectory.npz')['qpos'][:208],rtol=0,atol=1e-8)
        out.append(a)
        print(a['case'],a['success'],round(a['min_hold_lift_m']*100,3),round(a['final_xy_mm'],2),a['arm_velocity_exceeds'],a['other_contacts'])
    (base/'audit_all.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

