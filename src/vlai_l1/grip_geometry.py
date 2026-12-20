"""Cross-check the L1 grasp site and wrist optical axis against the vendor STL.

Local read-only geometry calculations, with an optional JSON report destination.
The lens and TCP are fitted assumptions. No robot motion or physical calibration.
"""

import argparse
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from layout import PKG, REV, TCP, URDF, WRIST_AXES, WRIST_POS, arr, origin


def mesh(urdf, part, hashes):
    geom = urdf.find(f"link[@name='l1_right_{part}']/collision")
    desc = geom.find('geometry/mesh')
    name = desc.get('filename').split('/')[-1]
    path = PKG / 'meshes' / name
    raw = path.read_bytes()
    hashes[name] = hashlib.sha256(raw).hexdigest()
    n = int.from_bytes(raw[80:84], 'little')
    assert len(raw) == 84 + 50*n
    fmt = [('normal', '<f4', 3), ('vertices', '<f4', (3, 3)), ('attr', '<u2')]
    v = np.frombuffer(raw, offset=84, dtype=fmt)['vertices'].astype(float)
    x = origin(geom)
    return (v * arr(desc.get('scale', '1 1 1'))) @ x[:3, :3].T + x[:3, 3]


def obstructed(p, q, triangles):
    """Two-sided segment/triangle intersection, excluding degenerate facets."""
    a = triangles[:, 0]
    e, f = triangles[:, 1] - a, triangles[:, 2] - a
    d = q - p
    h = np.cross(d, f)
    det = np.sum(e * h, axis=1)
    ok = np.abs(det) > 1e-15
    det[~ok] = 1
    s = p - a
    k = np.cross(s, e)
    u = np.sum(s * h, axis=1) / det
    v = np.sum(k * d, axis=1) / det
    t = np.sum(f * k, axis=1) / det
    return bool(np.any(ok & (u >= 0) & (v >= 0) & (u + v <= 1) &
                       (t > 1e-7) & (t < 1)))


def inspect():
    urdf = ET.parse(URDF)
    hashes = {'l1.urdf': hashlib.sha256(URDF.read_bytes()).hexdigest()}
    # Work in parallel guide axes at the midpoint of the two slides when closed.
    joint = [urdf.find(f"joint[@name='l1_right_finger_joint{i}']") for i in (1, 2)]
    poses = [origin(j) for j in joint]
    mid = np.mean([t[:3, 3] for t in poses], axis=0)
    rot = poses[0][:3, :3]
    assert np.allclose(rot, poses[1][:3, :3])
    assert np.allclose(rot, TCP[:3, :3])
    assert all(np.allclose(arr(j.find('axis').get('xyz')), [1, 0, 0]) for j in joint)
    assert float(joint[1].find('mimic').get('multiplier')) == -1
    hand = (mesh(urdf, 'hand', hashes) - mid) @ rot
    fingers = [mesh(urdf, side+'_finger', hashes) + (t[:3, 3]-mid) @ rot
               for side, t in zip(('right', 'left'), poses)]
    pads = []
    for finger, side in zip(fingers, [1, -1]):
        points = np.unique(finger.reshape(-1, 3), axis=0)
        depth = points[:, 0] * side
        pad = points[depth < depth.min() + .000001]
        pads.append(np.stack([pad.min(axis=0), pad.max(axis=0)]))
    tcp = (TCP[:3, 3] - mid) @ rot
    gap = pads[0][0, 0] - pads[1][1, 0]
    assert 0 < gap < .002
    for low, high in pads:
        assert np.all((low[1:] < tcp[1:]) & (tcp[1:] < high[1:]))
    # Infer an approximate mounting plane from two symmetric, large triangles
    # on the angled side protrusion. The URDF has no optical frame here.
    n = np.cross(hand[:, 1] - hand[:, 0], hand[:, 2] - hand[:, 0])
    area = np.linalg.norm(n, axis=1) * .5
    n /= np.maximum(2*area[:, None], 1e-18)
    mask = ((hand.mean(axis=1)[:, 1] > .045) & (area > .000515) &
            (n[:, 1] < -.5) & (n[:, 2] > .75))
    assert mask.sum() == 2
    center = np.mean(hand[mask], axis=(0, 1))
    normal = n[mask].mean(axis=0)
    normal /= np.linalg.norm(normal)
    camera = (arr(WRIST_POS) - mid) @ rot
    x, y = arr(WRIST_AXES).reshape(2, 3) @ rot
    optical = -np.cross(x, y)
    optical /= np.linalg.norm(optical)
    axis_error = np.degrees(np.arccos(np.clip(optical @ normal, -1., 1.)))
    assert axis_error < 1.
    assert 0 < (camera-center) @ normal < .005
    # Idealized sight lines for a 41 mm radius rim at the fixed inspection
    # waypoint. Test just the two OEM fingers and palm, not the full kitchen.
    opening = .040
    geometry = np.concatenate([hand, fingers[0]+[opening, 0, 0],
                               fingers[1]-[opening, 0, 0]])
    angle = np.linspace(0, 2*np.pi, 24, endpoint=False)
    ring = np.stack([.041*np.cos(angle), .041*np.sin(angle), np.full(24, .105)], axis=1)
    visible = {}
    for sign in (-1, 1):
        rim = ring + tcp + [sign*.041, 0., 0.]
        visible[str(sign)] = sum(not obstructed(camera, pt, geometry) for pt in rim)
    flange = origin(urdf.find("joint[@name='l1_right_hand_joint']"))
    return dict(
        revision=REV, sha256=hashes, units='metres, radians except as specified',
        description='CAD-derived estimates only. Verify TCP and cameras against hardware.',
        hand_from_tcp=TCP.tolist(), link7_from_tcp=(flange@TCP).tolist(),
        hand_from_guide_origin=mid.tolist(),
        guide_basis_in_hand=rot.tolist(),
        guide_axes='X finger1 opening, Y transverse, Z fingertip extension',
        closed_inner_pad_bounds_in_guide=np.array(pads).tolist(),
        closed_min_gap_m=float(gap), tcp_in_guide=tcp.tolist(),
        distal_extension_beyond_tcp_m=float(max(g[:, :, 2].max() for g in fingers)-tcp[2]),
        approximate_plane_center_in_hand=(mid+rot@center).tolist(),
        approximate_plane_normal_in_hand=(rot@normal).tolist(),
        lens_in_hand=arr(WRIST_POS).tolist(), lens_xyaxes_in_hand=arr(WRIST_AXES).tolist(),
        lens_to_tcp_m=float(np.linalg.norm(tcp-camera)),
        optical_to_plane_normal_deg=float(axis_error),
        lens_outward_distance_m=float((camera-center) @ normal),
        sightline_test='24 points per rim, 41mm radius, 105mm below TCP, 40mm slide travel. '
                       'Only hand and fingers tested. No camera intrinsics or depth validity tested.',
        clear_rim_ray_counts_by_x_sign=visible,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    result = json.dumps(inspect(), indent=2, allow_nan=False) + '\n'
    if args.out:
        args.out.write_text(result, encoding='utf-8')
    print(result)
