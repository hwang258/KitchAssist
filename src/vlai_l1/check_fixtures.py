"""Offline validation of a completed L1 fridge or tap run. No renderer required."""
import json,sys
from pathlib import Path
import numpy as np
from layout import URDF, ET
from hashlib import sha256

def check(folder):
    def read(n):
        return json.loads((folder/n).read_text(encoding='utf-8'))
    def sha(n):
        return sha256((folder/n).read_bytes()).hexdigest()
    fridge=(folder/'fridge_scene.xml').is_file()
    xml='fridge_scene.xml' if fridge else 'scene.xml'
    scene=ET.parse(folder/xml)
    w=scene.find('worldbody')
    result=read('result.json')
    assert result.get('success') and not result.get('reduced_fixture')
    assert not any(k.get('name','').startswith(('robot0_','mobilebase0_','openarm_','gripper0_')) for k in w.iter())
    vendor=ET.parse(URDF)
    for b in vendor.findall('link'):
        assert w.find(".//body[@name='%s']"%b.get('name')) is not None
    for cam in ('fyp_femto_bolt_rgb','fyp_femto_bolt_nfov'):
        assert w.find(".//body[@name='l1_body_link0']/camera[@name='%s']"%cam) is not None
    assert w.find(".//body[@name='l1_right_hand']/camera[@name='fyp_d405_wrist']") is not None
    assert len(scene.find('equality'))==2 and all('finger_joint2' in x.get('joint1','') for x in scene.find('equality'))
    actuators=scene.find('actuator')
    assert len(actuators)==16 and all(e.get('joint').startswith('l1_') for e in actuators)
    trace=read('trace.json')
    q=np.load(folder/'trajectory.npz')['qpos']
    c=np.load(folder/'actuation.npz')['ctrl']
    assert len(c)==len(q)*50 and len(trace)==len(q)*(1 if fridge else 5)
    assert np.isfinite(q).all() and np.isfinite(c).all()
    assert np.array_equal(q[0],np.load(folder/'init_state.npz')['qpos'])
    for k,e in enumerate(actuators):
        l,h=map(float,e.get('ctrlrange').split())
        assert c[:,k].min()>=l and c[:,k].max()<=h
    speed=result.get('max_abs_velocity',np.abs(np.diff(q[:,:18],axis=0)/.05).max(0).tolist())
    bad={}
    for i,j in enumerate(w.findall('.//joint')[:18]):
        name=j.get('name')
        orig=vendor.find("joint[@name='%s']"%name)
        assert np.allclose(np.fromstring(j.get('axis'),sep=' '),np.fromstring(orig.find('axis').get('xyz'),sep=' '))
        limit=orig.find('limit')
        if speed[i]>float(limit.get('velocity')):
            bad[name]=speed[i]
        assert float(limit.get('lower'))-.0001 <= q[:,i].min() and q[:,i].max() <= float(limit.get('upper'))+.0001
    if fridge:
        high=min(t['angle'] for t in trace if t['phase']=='hold')
        low=max(abs(t['angle']) for t in trace if t['phase']=='withdraw')
        counts=[sum(all(t['contact']) for t in trace if t['phase']==k) for k in ('pull','close')]
        assert counts==[result['bilateral_pull_samples'],result['bilateral_close_samples']]
        assert high>.70 and high==result['min_hold_rad'] and low==result['max_withdraw_angle']
        assert not result['other_contacts']
    else:
        high=min(t['angle'] for t in trace if t['phase']=='hold_on')
        low=max(abs(t['angle']) for t in trace if t['phase'] in ('withdraw','hold_off'))
        counts=[sum(t['finger_hits']>0 for t in trace if t['phase']==k) for k in ('lift','lower')]
        assert counts==result['contact_samples']
        assert high>.4 and high==result['open_min'] and low==result['closed_abs_max']
        assert not result['other_robot_contacts']
    assert min(counts)>0 and low<.10
    summary=dict(source={k:sha(k) for k in (xml,'init_state.npz','trajectory.npz','actuation.npz','trace.json','result.json')},
        seconds=len(c)*.001,frames=len(q),open_min_deg=np.degrees(high),close_max_abs_deg=np.degrees(low),
        final_deg=np.degrees(trace[-1]['angle']),contact_samples=counts,
        max_velocity= speed,velocity_exceeds=bad,velocity_hz=1000 if 'max_abs_velocity' in result else 20,
        non_task_joints_frozen=len(read('fixed_joints.json')) if (folder/'fixed_joints.json').exists() else 0,
        arm_contact_task_pass=True)
    print(folder,'open / closed (deg)',summary['open_min_deg'],summary['close_max_abs_deg'],'velocity flags',bad)
    (folder/'fixture_audit.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    for folder in sys.argv[1:]:
        check(Path(folder))

