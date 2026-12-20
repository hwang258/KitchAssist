"""Render the recorded VLAI L1 poses in their original RoboCasa scene.

Use --stills to check the framing without encoding the full video.
The bench and detail views are external observers. HEAD and WRIST use the
mounted simulated cameras in scene.xml. No pose interpolation or tracking.
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco as mj
import numpy as np

from rig import HEAD, WRIST, flags, write

FPS = 20


def cam(xyz, distance, az, el):
    c = mj.MjvCamera()
    c.type = mj.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = xyz
    c.distance = float(distance)
    c.azimuth = az
    c.elevation = el
    return c


def framing(m, d, cup):
    """Frame the physical shoulders, camera housing and cup at this lift setting."""
    left = d.xanchor[m.joint('l1_left_joint1').id]
    right = d.xanchor[m.joint('l1_right_joint1').id]
    shoulder = (left + right) * .5
    head = d.cam_xpos[m.camera(HEAD).id]
    top = max(head[2] + .050, shoulder[2] + .084)
    center = .60 * shoulder + .40 * cup
    center[2] = .5 * (top + cup[2] - .06)
    corners = np.array([head + [0, 0, .050], cup - [0, 0, .065],
                        left + [.12, 0, .08], right - [.12, 0, -.08]])

    def action(az, el, margin):
        a, e = np.deg2rad([az, el])
        up = np.array([-np.cos(a)*np.sin(e), -np.sin(a)*np.sin(e), np.cos(e)])
        front = np.array([np.cos(a)*np.cos(e), np.sin(a)*np.cos(e), np.sin(e)])
        slope = np.tan(np.deg2rad(m.vis.global_.fovy / 2))
        rel = corners - center
        distance = max(1.02, float(np.max(np.abs(rel @ up)/(margin*slope) - rel @ front)))
        return cam(center, distance, az, el)

    # The island blocks a frontal floor-level view. Look along the aisle from
    # the robot's right side for the lift, chassis and wheels in overview.png.
    body = d.xpos[m.body('l1_body_link0').id]
    side = [body[0], body[1] - .05, top * .49]
    return dict(
        overview=cam(side, 1.96, 1.5, -13),
        kitchen=cam([3.15, -2.45, .35], 7.3, 90, -76),
        bench=action(55, -19, .84),
        hero=action(51, -16, .89),
        detail=cam(cup + [0, 0, .079], .53, 66, -15),
    )


def render(run, stills=False):
    result = json.loads((run/'result.json').read_text(encoding='utf-8'))
    trace = json.loads((run/'trace.json').read_text(encoding='utf-8'))
    with np.load(run/'trajectory.npz') as saved:
        q = saved['qpos']
    if not len(trace) or len(trace) != len(q):
        raise ValueError('Need one recorded qpos sample per trace row')
    if not np.allclose(np.diff([row['time'] for row in trace]), 1 / FPS, atol=1e-6, rtol=0):
        raise ValueError('Trace timestamps must be 20 Hz')
    if result['mode'] not in ('head', 'dual'):
        raise ValueError('Expected head or dual capture mode')
    m = mj.MjModel.from_xml_path(str(run/'scene.xml'))
    d = mj.MjData(m)
    obj = m.body('obj_main').id
    tcp = m.site('fyp_tcp').id
    assert m.cam_bodyid[m.camera(WRIST).id] == m.body('l1_right_hand').id
    d.qpos[:] = q[0]
    mj.mj_forward(m, d)
    views = framing(m, d, np.asarray(result['cup_start']))
    opts = flags()
    errs, tcp_errs = [], []
    with ExitStack() as stack:
        renderer = stack.enter_context(mj.Renderer(m, width=960, height=540))
        if not stills:
            video = stack.enter_context(imageio.get_writer(
                run/'replay.mp4', 'FFMPEG', fps=FPS, codec='libx264', quality=8,
                macro_block_size=1, ffmpeg_params=['-threads', '4', '-preset', 'fast',
                                                  '-movflags', '+faststart']))

        def camera(view):
            renderer.update_scene(d, camera=view, scene_option=opts)
            return renderer.render().copy()

        for i, (pose, row) in enumerate(zip(q, trace, strict=True)):
            phase = row['phase']
            first = not i or phase != trace[i-1]['phase']
            still = first and (not i or phase in ('align', 'hold', 'retreat'))
            d.qpos[:] = pose
            d.time = float(row['time'])
            mj.mj_forward(m, d)
            errs.append(float(np.linalg.norm(d.xpos[obj] - row['cup'])))
            if 'gripper' in row:
                tcp_errs.append(float(np.linalg.norm(d.site_xpos[tcp] - row['gripper'])))
            if stills and not still:
                continue
            if not i:
                imageio.imwrite(run/'kitchen.png', camera(views['kitchen']))
                fovy = m.vis.global_.fovy
                try:
                    m.vis.global_.fovy = 53.
                    imageio.imwrite(run/'overview.png', camera(views['overview']))
                finally:
                    m.vis.global_.fovy = fovy
            if first and phase == 'hold':
                imageio.imwrite(run/'hero.png', camera(views['hero']))
            detail = camera(views['detail'])
            if result['mode'] == 'head':
                panel = detail
            else:
                panel = np.vstack([np.hstack([camera(views['bench']), detail]),
                                   np.hstack([camera(HEAD), camera(WRIST)])])
            if still:
                imageio.imwrite(run/(phase+'.png'), panel)
            if not stills:
                video.append_data(panel)
            if i % 40 == 0:
                print(run, i, phase, flush=True)
    meta = dict(frames=len(q), max_trace_deviation_m=max(errs),
                max_tcp_deviation_m=max(tcp_errs, default=None),
                mode=result['mode'], fps=FPS, stills_only=stills,
                source='VLAI L1 recorded qpos re-render, external views and mounted virtual cameras')
    write(run/('stills.json' if stills else 'replay.json'), meta)
    print(run, 'done', meta, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--stills', action='store_true')
    cli.add_argument('runs', nargs='+', type=Path)
    args = cli.parse_args()
    for folder in args.runs:
        render(folder, args.stills)
