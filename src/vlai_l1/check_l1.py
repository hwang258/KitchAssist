"""Read-only model and prior-sample checks. No ROS, hardware or simulator calls."""
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET
import numpy as np

HERE = Path(__file__).resolve().parent
SDK = HERE / 'sdk'
REV = '658f183eb41a2492984c59e35fa67ccc63bd91f7'
PACKAGE = SDK / 'publish/modules/src/l1_description'
EVIDENCE = HERE.parents[2] / 'evidence/2026-12-13'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    assert subprocess.check_output(['git', '-C', str(SDK), 'rev-parse', 'HEAD'], text=True).strip() == REV
    model = PACKAGE / 'l1.urdf'
    robot = ET.parse(model)
    joints = {j.get('name'): j for j in robot.findall('joint')}
    links = {l.get('name') for l in robot.findall('link')}
    parents = {j.find('child').get('link'): j.find('parent').get('link') for j in joints.values()}
    assert len(parents) == len(joints) == len(links)-1
    for link in links:
        seen = set()
        while link in parents:
            assert link not in seen
            seen.add(link)
            link = parents[link]
        assert link == 'l1_base_link'
    meshes = {}
    for mesh in robot.findall('.//mesh'):
        name = mesh.get('filename')
        assert name.startswith('package://l1_description/meshes/')
        path = PACKAGE / name.removeprefix('package://l1_description/')
        if name in meshes:
            continue
        raw = path.read_bytes()
        triangles = int.from_bytes(raw[80:84], 'little')
        assert triangles > 0 and len(raw) == 84 + 50*triangles
        meshes[name] = dict(sha256=digest(path), binary_stl_triangles=triangles)
    names = [f'l1_{side}_joint{i}' for side in ('left', 'right') for i in range(1, 8)]
    limits = {k: {a: float(v) for a, v in joints[k].find('limit').attrib.items()} for k in names}
    for side in ('left','right'):
        follower = joints[f'l1_{side}_finger_joint2'].find('mimic')
        assert follower.get('joint') == f'l1_{side}_finger_joint1' and float(follower.get('multiplier')) == -1
    arms = np.array([[limits[k][a] for a in ('lower','upper','velocity')] for k in names])
    trials = {}
    for file in sorted((EVIDENCE / 'openarm_rgbd/runs').glob('*/*/trajectory.npz')):
        with np.load(file) as trajectory:
            q = trajectory['qpos']
            dt = float(trajectory['dt'])
        assert q.shape[0] == 226 and abs(dt-.05) < 1e-9
        # Original OpenArm state order is two blocks of seven hinges and two fingers.
        original = ET.parse(file.with_name('scene.xml'))
        hinges = [j.get('name') for j in original.findall('.//worldbody//joint')][:18]
        assert [hinges[i] for i in [*range(7),*range(9,16)]] == [n.replace('l1_', 'openarm_') for n in names]
        angles = q[:, [*range(7),*range(9,16)]]
        extrema = np.minimum(angles.min(axis=0)-arms[:,0], arms[:,1]-angles.max(axis=0))
        speeds = np.abs(np.diff(angles, axis=0)/dt).max(axis=0)
        trials[file.parent.name] = dict(sha256=digest(file), frames=len(q), dt_s=dt,
            min_position_margin_rad=float(np.min(extrema)),
            outside_pos=[n for n, x in zip(names,extrema) if x < 0],
            over_urdf_velocity=[n for n, x in zip(names,speeds > arms[:,2]) if x],
            sampled_max_speed_rad_s=dict(zip(names, speeds.tolist())))
    assert len(trials) == 8
    return dict(revision=REV, urdf_sha256=digest(model), link_count=len(links),
        joint_count=len(joints), stl_count=len(meshes), meshes=meshes,
        camera_links=[l for l in links if any(k in l.lower() for k in ('camera','d405','femto'))],
        arm_limits_urdf=limits, baseline='OpenArm v1, numerical index correspondence only. '
        'Joint frames, signs, offsets, TCP, collision, velocity settings and dynamics not validated.',
        old_trajectory_samples=trials)


if __name__ == '__main__':
    result = audit()
    target = EVIDENCE / 'vlai_l1' / 'check.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(target, result['link_count'], result['joint_count'], result['stl_count'])
    for name, case in result['old_trajectory_samples'].items():
        print(name, round(case['min_position_margin_rad'],6), case['over_urdf_velocity'])
