"""One independent simulation per command. Never calls hardware.
Only the RGB-D estimators set the point used by the arm planner. Fixed survey
poses, known relative dimensions and start states are part of each benchmark.
"""
from pathlib import Path
import argparse, json, os, shutil, sys, hashlib
import xml.etree.ElementTree as ET
from intent import parse

HERE=Path(__file__).resolve().parent
def save(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def status(folder,txt):
    print(txt,flush=True)
    (folder/'status.txt').write_text(txt,encoding='utf-8')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def cup(folder):
    from experiment import Vision,one
    from replay import render
    from report import inspect
    status(folder,'加载抓杯视觉模型，定位杯沿')
    os.environ.pop('L1_CACHE',None)
    worker=Vision()
    try: one(worker,folder/'grasp',9,'dual',0.)
    finally:worker.close()
    run=folder/'grasp'
    result=json.loads((run/'result.json').read_text())
    for name in ('head','wrist'):
        if (run/name/'prediction.png').is_file():
            (folder/name).mkdir(exist_ok=True)
            shutil.copyfile(run/name/'prediction.png',folder/name/'overlay.png')
    if result['success']:
        status(folder,'夹持测试完成，正在渲染抓杯回放')
        inspect(run)
        render(run)
        shutil.copyfile(run/'replay.mp4',folder/'replay.mp4')
    save(folder/'result.json',result)

def fixture(folder,cmd,shift,video):
    import numpy as np, mujoco as mj
    from scipy.spatial.transform import Rotation as R
    from layout import LEFT
    from rig import capture
    from handle_rgbd import measure,start_angle,rot,lever
    from inspect_rgbd import solve
    fr=cmd['task']=='fridge'
    close=cmd['action']=='close'; opened=cmd['action']=='open'
    a0=start_angle(fr,close);a1=start_angle(fr,True)
    src=HERE/('fridge_full02/fridge_scene.xml' if fr else 'faucet03/scene.xml')
    xml=folder/('fridge_scene.xml' if fr else 'scene.xml')
    status(folder,'加载 U 型厨房与 L1 双臂模型')
    if shift:
        # Held-out translation test. The planner never receives this displacement.
        doc=ET.parse(src)
        node=doc.find(".//body[@name='%s']"%('fridge_right_group_main' if fr else 'sink_island_group_main'))
        pos=np.fromstring(node.get('pos'),sep=' ')
        pos[1 if fr else 0]+=shift*.001
        node.set('pos',' '.join(map(str,pos)))
        doc.write(xml,encoding='utf-8')
    else:shutil.copyfile(src,xml)
    if fr:shutil.copyfile(xml,folder/'scene.xml')
    m=mj.MjModel.from_xml_path(str(xml));d=mj.MjData(m)
    m.vis.global_.offwidth=1280;m.vis.global_.offheight=720
    assert m.nu==16 and m.neq==2 and m.nq==19 and abs(m.opt.timestep-.001)<1e-9
    assert all(m.actuator(i).trnid[0]<18 for i in range(16))
    index=m.joint('fyp_fridge_hinge' if fr else 'sink_island_group_handle_joint').qposadr[0]
    assert index==18
    handle=m.geom('fyp_fridge_handle' if fr else 'sink_island_group_handle_main').id
    fingers=[m.geom('l1_right_'+k+'_finger_collision').id for k in ('left','right')]
    gfree=.029 if fr else .014
    gap0=.060 if fr else .040
    # Survey postures in joint space. No prior actuator trajectory or target lookup.
    if fr:
        survey=[-1.2344,.4768,-.5902,1.7185,1.4682,-.70045,1.38842] if close else [-.43676,1.22785,-.70414,.80703,1.28804,.49240,.56710]
    else:
        survey=[1.37228,1.82175,-1.00557,.89833,.46370,.37759,-.75091] if close else [.99632,2.08396,-1.06650,1.27434,1.02903,.19739,-.78156]
    d.qpos[:]=[*LEFT,.024,-.024,*survey,gfree,-gfree,a0]
    d.ctrl[[7,15]]=[.024,gfree]
    mj.mj_forward(m,d)
    np.savez(folder/'init_state.npz',qpos=d.qpos,qvel=d.qvel,ctrl=d.ctrl)
    cfg=dict(task=cmd,base_scene_sha256=sha(src),shift_mm=shift,initial_angle=a0,mujoco=mj.__version__,
         seed=42,layout=6,style=9,station='fixed',survey=survey,source={f:sha(HERE/f) for f in
                  ['command.py','intent.py','handle_rgbd.py','inspect_rgbd.py','rig.py','fixture_video.py']})
    save(folder/'config.json',cfg)
    status(folder,'头部 Femto Bolt 识别把手并估计抓点')
    capture(m,d,folder,'head')
    head=measure(folder/'head',fr,close)
    print('head',head,flush=True)
    kp=np.array([460,460,280,350,95,90,80])
    kd=np.array([28,28,12,14,1.8,1.65,1.65])
    speed=np.zeros(18)
    frames=[];trace=[];controls=[];other=set();events=[];hit=set()
    q=np.array(survey);g=gfree; dt=.001
    def step(phase,goal,vel,gap):
        i=len(controls)
        d.ctrl[:7]=kp*(LEFT-d.qpos[:7])-kd*d.qvel[:7]+d.qfrc_bias[:7]
        d.ctrl[8:15]=kp*(goal-d.qpos[9:16])+kd*(vel-d.qvel[9:16])+d.qfrc_bias[9:16]
        d.ctrl[15]=gap
        d.ctrl[:]=np.clip(d.ctrl,*m.actuator_ctrlrange.T)
        if i%50==0:frames.append(d.qpos.copy())
        controls.append(d.ctrl.copy())
        mj.mj_step(m,d)
        np.maximum(speed,np.abs(d.qvel[:18]),out=speed)
        for contact in d.contact:
            u,v=map(int,contact.geom)
            if v==handle:u,v=v,u
            if u==handle and v in fingers:hit.add(v)
            else:
                names=(m.geom(u).name,m.geom(v).name)
                if any(s.startswith('l1_') for s in names):other.add(names)
        # Only the scorer reads the passive joint. Never fed to planning.
        if (i+1)%(50 if fr else 10)==0:
            trace.append(dict(phase=phase,time=float(d.time),angle=float(d.qpos[index]),contact=[f in hit for f in fingers],finger_hits=len(hit)))
            hit.clear()
    def point(xyz,a,gap):
        vector=lever(fr)
        origin=xyz-rot(fr,a0)@vector
        if fr:
            ori=rot(True,a)@R.from_euler('y',.5166-.13017*a/.76).as_matrix()@np.array([[0,0,1],[1,0,0],[0,1,0]])
            shift=-gap*ori[:,2]
        else:
            ori=R.from_rotvec([.65-.40*a,0,0]).as_matrix()@np.array([[0.,1.,0.],[0.,0.,-1.],[-1.,0.,0.]])
            shift=np.array([0.,gap,gap*1.45])
        return origin+rot(fr,a)@vector+shift,ori
    def move(phase,xyz,a,gap,jaw,minsec=.8):
        nonlocal q,g
        tip,ori=point(xyz,a,gap)
        goal,err=solve(m,q,tip,ori)
        if err>.0018:raise ValueError('Unreachable visual waypoint: '+str(err))
        delta=goal-q
        seconds=max(minsec,1.5*max(abs(delta[:6]))/.17)
        n=int(np.ceil(seconds/.05))*50
        events.append(dict(phase=phase,tip=tip.tolist(),error_m=float(err),steps=n))
        for i in range(n):
            t=(i+1)/n;s=t*t*(3-2*t)
            step(phase,q+delta*s,delta*(6*t*(1-t)/(n*dt)),g+s*(jaw-g))
        q=goal;g=jaw
    status(folder,'根据头部测量接近目标，准备腕部复核')
    move('inspect',head,a0,gap0,gfree)
    capture(m,d,folder,'wrist')
    wrist=measure(folder/'wrist',fr,close,head)
    vis=dict(head_xyz=head.tolist(),wrist_xyz=wrist.tolist(),correction_mm=float(np.linalg.norm(head-wrist)*1000),
             wrist_time=float(d.time),algorithm='RGB gate + registered metric point cloud + relative CAD offsets',
             basis='head -> approach; wrist -> final pinch and arc',known_initial_angle=a0,
             height_source='head' if fr else 'wrist',planned_anchor=(wrist-rot(fr,a0)@lever(fr)).tolist())
    save(folder/'vision.json',vis)
    print('wrist',vis,flush=True)
    move('adjust',wrist,a0,gap0,gfree)
    status(folder,'腕部 D405 已复核抓点，右臂执行接触操作')
    if fr:
        move('approach',wrist,a0,.030,gfree)
        move('align',wrist,a0,0.,gfree)
        move('pinch',wrist,a0,0.,0.)
        if not close:
            for a in np.linspace(.04,.76,19):move('pull',wrist,a,0.,0.,.35)
            move('hold',wrist,a1,0.,0.)
        if not opened:
            for a in np.linspace(.72,0.,19):move('close',wrist,a,0.,0.,.35)
            move('hold_off',wrist,0.,0.,0.)
        end=a1 if opened else 0.
        move('release',wrist,end,0.,gfree)
        move('withdraw',wrist,end,.030,gfree)
        move('withdraw',wrist,end,gap0,gfree)
    else:
        ik=mj.MjData(m);site=m.site('fyp_tcp').id
        lim=m.jnt_range[9:16];Jp=np.zeros((3,m.nv)); Jr=np.zeros_like(Jp)
        prev=np.array([a0,gap0,gfree])
        plan=[('approach',5.6 if close else 4.5,a0,0,gfree),('pinch',.6,a0,0,0.)]
        if not close:plan+=[('lift',26.,a1,0,.0),('hold_on',1.,a1,0,.0)]
        if not opened:plan+=[('lower',30.,0.,0,.0),('settle',.75,0,0,.0),('hold_off',1.,0,0,.0)]
        end=a1 if opened else 0.
        plan+=[('release',.6,end,0,gfree),('withdraw',5.6 if opened else 4.5,end,gap0,gfree)]
        for phase,sec,theta,gap,jaw in plan:
            n=round(sec/.01)
            peak=0
            for k in range(n):
                t=(k+1)/n;s=t*t*(3-2*t)
                target=(1-s)*prev+s*np.array([theta,gap,jaw])
                tip,ori=point(wrist,*target[:2])
                candidate=q.copy()
                for _ in range(15):
                    ik.qpos[9:16]=candidate
                    mj.mj_kinematics(m,ik);mj.mj_comPos(m,ik);mj.mj_jacSite(m,ik,Jp,Jr,site)
                    delta=np.r_[tip-ik.site_xpos[site],.2*R.from_matrix(ori@ik.site_xmat[site].reshape(3,3).T).as_rotvec()]
                    if np.linalg.norm(delta)<1e-6:break
                    J=np.vstack((Jp[:,9:16],.2*Jr[:,9:16]))
                    candidate=np.clip(candidate+J.T@np.linalg.solve(J@J.T+.00002*np.eye(6),delta),lim[:,0]+.006,lim[:,1]-.006)
                peak=max(peak,float(np.linalg.norm(delta)))
                if peak>.002:raise ValueError('Unreachable lever arc: '+str(peak))
                for i in range(10):
                    step(phase,q+(candidate-q)*(i+1)/10,(candidate-q)*100,target[2])
                q=candidate
            prev=np.array([theta,gap,jaw])
            events.append(dict(phase=phase,error_m=peak,tip=tip.tolist(),steps=n*10))
            print(phase,trace[-1],flush=True)
    np.savez_compressed(folder/'trajectory.npz',qpos=frames,dt=.05)
    np.savez_compressed(folder/'actuation.npz',ctrl=controls,dt=.001)
    save(folder/'trace.json',trace);save(folder/'waypoints.json',events)
    high=min((r['angle'] for r in trace if r['phase'] in ('hold','hold_on') or (opened and r['phase']=='withdraw')),default=None)
    low=None if opened else max(abs(r['angle']) for r in trace if r['phase'] in ('hold_off','withdraw'))
    counts=[sum(r['finger_hits']>=(2 if fr else 1) for r in trace if r['phase']==mode) for mode in (('pull','close') if fr else ('lift','lower'))]
    released=all(t['finger_hits']==0 for t in trace[-5:])
    ok=((close or (high>(.7 if fr else .40) and counts[0]>0)) and
        (opened or (low<.10 and counts[1]>0)) and released and not other)
    # Ground truth is confined to post-run diagnostics and never passed to the estimators.
    truth=mj.MjData(m);truth.qpos[:]=frames[0];mj.mj_forward(m,truth)
    ref=truth.geom_xpos[handle].copy()+([0.,0.,.047086] if fr else -.070*truth.geom_xmat[handle].reshape(3,3)[:,1])
    flags={m.joint(i).name:float(speed[i]) for i in list(range(6))+list(range(9,15)) if speed[i]>.2}
    result=dict(success=bool(ok),open_min=high,closed_max=low,contact_samples=counts,
         contact_period_ms=50 if fr else 10,other_contacts=sorted(other),released=released,
         initial_angle=a0,final_angle=float(d.qpos[index]),seconds=len(controls)/1000,
         max_velocity=speed.tolist(),j1_j6_speed_flags=flags,posthoc_reference=ref.tolist(),
         head_error_mm=float(1000*np.linalg.norm(head-ref)),wrist_error_mm=float(1000*np.linalg.norm(wrist-ref)))
    save(folder/'result.json',result)
    print('RESULT',result,flush=True)
    if video:
        status(folder,'已完成接触仿真，正在生成四视角回放')
        from fixture_video import render
        render(folder,False)

def run(text,out,shift=0,video=True):
    cmd=parse(text)
    out.mkdir(parents=True,exist_ok=False)
    save(out/'command.json',cmd)
    try:
        if cmd['task']=='cup':cup(out)
        else:fixture(out,cmd,shift,video)
        status(out,'运行结束，请查看判定和回放')
    except Exception as exc:
        save(out/'error.json',dict(reason=str(exc),type=type(exc).__name__))
        status(out,'实验中止，查看 error.json')
        raise
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--text')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--shift-mm',type=float,default=0)
    parser.add_argument('--no-video',action='store_true')
    args=parser.parse_args()
    if abs(args.shift_mm)>12:parser.error('Test perturbation must be within 12 mm.')
    if args.text:
        if not args.out:parser.error('Supply --out DIR')
        run(args.text,args.out,args.shift_mm,not args.no_video)
    else:
        import tempfile
        base=HERE/'interactive';base.mkdir(exist_ok=True)
        print('L1 仿真  |  输入一句指令，输入 q 退出。每条指令独立初始化。')
        while True:
            try:text=input('厨房指令 > ').strip()
            except (EOFError,KeyboardInterrupt):break
            if text.lower() in ('q','退出','quit','exit'):break
            try:
                parse(text)
                out=Path(tempfile.mkdtemp(prefix='tty_',dir=base))/'run'
                print('记录目录',out)
                run(text,out)
            except Exception as exc:print('未执行或运行中止',exc)

