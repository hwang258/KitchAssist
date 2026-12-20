"""Repeat the estimator and inspect recorded outcomes, without a simulator."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import cv2

from handle_rgbd import locate
from intent import parse

HERE = Path(__file__).resolve().parent
TRIALS = ('vc_fr1 vc_fa1 vc_fropen1 vc_frclose1 vc_faopen1 vc_faclose1 '
          'vc_frshift1 vc_fashift1 vc_faopen2 vc_faclose2').split()
WEB = ('7c7eab0d0c05de97705a', 'a18edadcda81b58bcdfa')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def png(path):
    img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    assert img is not None
    return img


def audit(root, d):
    cfg = read(d/'config.json')
    task = cfg['task']
    assert parse(task['text']) == task == read(d/'command.json')
    fr = task['task'] == 'fridge'
    closing, opening = task['action'] == 'close', task['action'] == 'open'
    for filename, expected in cfg['source'].items():
        f = HERE/filename
        if filename == 'command.py' and sha(f.read_bytes()) != expected:
            f = root/'vc_archive/command_v1.py'
        assert sha(f.read_bytes()) == expected, (d.name, filename)
    xml_hash = sha((d/'scene.xml').read_bytes())
    if not cfg['shift_mm']:
        assert xml_hash == cfg['base_scene_sha256']
    if fr:
        assert sha((d/'fridge_scene.xml').read_bytes()) == xml_hash
    traj = np.load(d/'trajectory.npz')['qpos']
    ctrl = np.load(d/'actuation.npz')['ctrl']
    np.testing.assert_array_equal(np.load(d/'init_state.npz')['qpos'], traj[0])
    assert ctrl.shape == (50*len(traj),16) and np.isfinite(ctrl).all()
    vis = read(d/'vision.json')
    result = read(d/'result.json')
    prior = None
    for cam in ('head', 'wrist'):
        directory = d/cam
        m, info = read(directory/'capture.json'), read(directory/'measure.json')
        assert m['scene_xml_sha256'] == xml_hash
        qpos = np.load(directory/'qpos.npy')
        assert sha(qpos.astype('<f8').tobytes()) == m['snapshot_qpos_sha256']
        np.testing.assert_allclose(qpos, traj[round(m['time']/.05)], atol=1e-10, rtol=0)
        rgb = png(directory/'input.png')[:,:,::-1].copy()
        dep = np.load(directory/'depth.npy')
        for key, arr in [('rgb',rgb),('depth',dep)]:
            assert sha(arr.tobytes()) == m[key+'_sha256'] == info[key+'_sha256']
        xyz, mask, pix, _ = locate(rgb, dep, m, fr, closing, prior)
        np.testing.assert_array_equal(mask, png(directory/'inliers.png'))
        np.testing.assert_array_equal(pix, info['pix'])
        for other in [info['xyz'],vis[cam+'_xyz']]:
            np.testing.assert_allclose(xyz,other,atol=1e-10,rtol=0)
        error = 1000*np.linalg.norm(xyz - result['posthoc_reference'])
        assert abs(error-result[cam+'_error_mm']) < 1e-6
        for key, image, depth in [('blank',np.full_like(rgb,127),dep),
                                   ('no_depth',rgb,np.full_like(dep,np.nan))]:
            try:
                locate(image,depth,m,fr,closing,prior)
            except ValueError as exc:
                assert str(exc) == info['negative_controls'][key]
            else:
                raise AssertionError((d.name,cam,key))
        prior = xyz
    rows = read(d/'trace.json')
    assert len(rows)*(50 if fr else 10) == len(ctrl) and result['seconds'] == len(ctrl)/1000
    assert all(sum(row['contact']) == row['finger_hits'] for row in rows)
    assert all(not any(row['contact']) for row in rows[-5:])
    assert result['released'] and not result['other_contacts']
    modes = ('pull','close') if fr else ('lift','lower')
    counts = [sum(row['finger_hits'] >= (2 if fr else 1) for row in rows if row['phase']==mode)
              for mode in modes]
    assert counts == result['contact_samples']
    if not closing:
        angles = [row['angle'] for row in rows if row['phase'] in ('hold','hold_on')
                  or (opening and row['phase']=='withdraw')]
        assert counts[0] and min(angles) == result['open_min'] > (.70 if fr else .40)
    if not opening:
        angles = [abs(row['angle']) for row in rows if row['phase'] in ('hold_off','withdraw')]
        assert counts[1] and max(angles) == result['closed_max'] < .1
    assert result['success']
    peak = max(result['max_velocity'][:6] + result['max_velocity'][9:15])
    assert (peak > .2) == bool(result['j1_j6_speed_flags']) == (d.name in ('vc_faopen1','vc_faclose1'))
    return dict(id=d.name,command=task,vision_reproduced=True,rejections=4,contacts=counts,
                open_min_rad=result['open_min'],closed_abs_max_rad=result['closed_max'],
                head_error_mm=result['head_error_mm'],wrist_error_mm=result['wrist_error_mm'],
                target=vis['wrist_xyz'],j1_j6_peak_rad_s=peak,task_pass=True,
                speed_pass=bool(peak<=.2),sha_command=cfg['source']['command.py'])


def main(root):
    assert __debug__, 'Run without -O'
    records = {}
    for key in TRIALS:
        assert (root/(key+'.exit')).read_text().strip() == '0'
        records[key] = audit(root, root/key)
    shifts = {}
    for base, shifted, offset in [('vc_fr1','vc_frshift1',[0,8,0]),('vc_fa1','vc_fashift1',[-8,0,0])]:
        delta = (np.array(records[shifted]['target']) - records[base]['target'])*1000
        residual = float(np.linalg.norm(delta-offset))
        # Report the complete 3D difference, including any transverse drift.
        # Displacement diagnostics do not replace the physical success criteria.
        shifts[shifted] = dict(applied_mm=offset,estimated_mm=delta.tolist(),residual_mm=residual,
                               within_1mm_3d=bool(residual<1.))
    web = {}
    checks = {entry['job']['id']:entry for entry in read(root/'web_check.json')}
    for key, base in zip(WEB,('vc_fr1','vc_fa1')):
        d = root/'interactive'/key
        web[key] = audit(root,d)
        for name in ('actuation.npz','trajectory.npz'):
            arr, ref = np.load(d/name), np.load(root/base/name)
            for field in ref.files:
                np.testing.assert_array_equal(arr[field],ref[field])
        check = checks[key]
        assert check['status'] == 206 and check['length'] == 1024
        assert check['job']['success'] and not check['job']['example']
        assert check['job']['text'] == web[key]['command']['text']
        assert (d/'fixture_raw.mp4').stat().st_size == int(check['range'][0].split('/')[-1])
    summary = dict(trials=records,translations=shifts,interactive_repeats=web,
                   negative_controls_rejected=4*(len(records)+len(web)))
    (root/'command_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Verified',len(records),'trials,',len(web),'web repeats,',summary['negative_controls_rejected'],
          'invalid RGB-D inputs rejected. First two single faucet runs exceeded speed limits as documented.')
    print(shifts)


if __name__ == '__main__':
    main(Path(sys.argv[1]))

