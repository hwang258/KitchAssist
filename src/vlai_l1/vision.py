"""Offline, local-checkpoint perception worker. No MuJoCo state or object pose inputs."""
import os, sys, json, hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForZeroShotObjectDetection,AutoProcessor
ROOT=Path(__file__).resolve().parents[1]
sam_dir=ROOT/'src-sim/mobile-sam'
sys.path.insert(0,str(sam_dir))
# timm is pure Python. Load just this package from the existing vision environment.
import importlib.util
timmpath=Path.home()/'.local/share/fyp-robocasa-4090/perception/lib/python3.10/site-packages/timm/__init__.py'
if not importlib.util.find_spec('timm') and timmpath.exists():
    spec=importlib.util.spec_from_file_location('timm',timmpath)
    sys.modules['timm']=module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
from mobile_sam import sam_model_registry,SamPredictor
torch.set_num_threads(3)
torch.manual_seed(17)
device=os.environ.get('FYP_DEVICE','cuda')
folder=ROOT/'weights/perception/grounding-dino-tiny'
proc=AutoProcessor.from_pretrained(folder,local_files_only=True)
dino=AutoModelForZeroShotObjectDetection.from_pretrained(folder,local_files_only=True).eval().to(device)
sam=SamPredictor(sam_model_registry['vit_t'](checkpoint=str(sam_dir/'weights/mobile_sam.pt')).eval().to(device))
print('vision ready',torch.__version__,torch.cuda.get_device_name() if device=='cuda' else 'cpu',file=sys.stderr)

def project_box(meta,prior):
    # Project a short cylinder spanning the approximate cup mouth and wall.
    t=np.linspace(0,2*np.pi,64,endpoint=False)
    r=prior['rim_radius']+.005
    cloud=np.vstack([np.array(prior['xyz'])+np.stack((r*np.cos(t),r*np.sin(t),np.full_like(t,z)),1)
                     for z in [-.09,.003]])
    p=(cloud-np.array(meta['world_cam_pos']))@np.array(meta['world_cam_rot'])
    if np.any(p[:,2]>=0):
        return None
    u=meta['cx']-meta['fx']*p[:,0]/p[:,2]
    v=meta['cy']+meta['fy']*p[:,1]/p[:,2]
    return [max(0,float(u.min())),max(0,float(v.min())),min(meta['width']-1,float(u.max())),min(meta['height']-1,float(v.max()))]

def infer(out,prior=None,blank=False):
    meta=json.loads((out/'capture.json').read_text())
    im=np.array(Image.open(out/'input.png').convert('RGB'))
    dep=np.load(out/'depth.npy')
    assert hashlib.sha256(im.tobytes()).hexdigest()==meta['rgb_sha256']
    assert hashlib.sha256(dep.tobytes()).hexdigest()==meta['depth_sha256']
    rep={k:meta[k] for k in ('camera','snapshot_qpos_sha256','scene_xml_sha256','depth_sha256','rgb_sha256','time')}
    rep.update(allowed=False,blank=blank)
    if blank:
        im[:]=127
        rep['rgb_sha256']=hashlib.sha256(im.tobytes()).hexdigest()
    if prior is None:
        inp=proc(images=Image.fromarray(im),text='cup.',return_tensors='pt').to(device)
        with torch.inference_mode():
            pr=dino(**inp)
        ds=proc.post_process_grounded_object_detection(pr,inp.input_ids,threshold=.25,text_threshold=.25,
                                      target_sizes=[im.shape[:2]])[0]
        rep.update(prompt='cup.',score=0,threshold=.50)
        if len(ds['scores'])==0:
            return dict(rep,reason='no cup candidate')
        i=int(ds['scores'].argmax())
        rep['score']=float(ds['scores'][i])
        box=ds['boxes'][i].cpu().tolist()
        if rep['score']<.50:
            return dict(rep,reason='low detection confidence')
    else:
        assert prior['allowed'] and prior['scene_xml_sha256']==meta['scene_xml_sha256']
        box=project_box(meta,prior)
        if box is None or box[2]-box[0]<20 or box[3]-box[1]<20:
            return dict(rep,reason='projected region outside wrist view')
        rep.update(prior_rgb_sha256=prior['rgb_sha256'],prompt='projected head estimate as SAM box')
    rep['bbox']=box
    with torch.inference_mode():
        sam.set_image(im)
        mask,s,_=sam.predict(box=np.array(box),multimask_output=False)
    mask=mask[0].astype(bool)
    if not blank:
        Image.fromarray(mask.astype(np.uint8)*255).save(out/'prediction.png')
    rep['sam_score']=float(s[0])
    ys,xs=np.where(mask&np.isfinite(dep)&(dep>0))
    z=dep[ys,xs]
    rep['mask_points']=len(xs)
    if len(z)<80:
        return dict(rep,reason='insufficient valid depth')
    v=np.column_stack(((xs-meta['cx'])*z/meta['fx'],-(ys-meta['cy'])*z/meta['fy'],-z))
    pts=np.asarray(meta['world_cam_pos'])+v@np.asarray(meta['world_cam_rot']).T
    med=np.median(pts,axis=0)
    clean=pts[np.linalg.norm(pts-med,axis=1)<.12]
    if len(clean)<80: return dict(rep,reason='insufficient points in cluster')
    ceiling=np.percentile(clean[:,2],98)
    rim=clean[(clean[:,2]>ceiling-.004)&(clean[:,2]<ceiling+.003)]
    if len(rim)<12: return dict(rep,reason='insufficient rim samples')
    xy=rim[:,:2]
    rng=np.random.default_rng(17)
    best=None
    for _ in range(300):
        q=xy[rng.choice(len(xy),3,replace=False)]
        a=2*(q[1:]-q[0])
        b=(q[1:]**2).sum(1)-(q[0]**2).sum()
        if abs(np.linalg.det(a))<1e-6: continue
        c=np.linalg.solve(a,b)
        rad=np.linalg.norm(q[0]-c)
        if not .020<rad<.065: continue
        err=np.abs(np.linalg.norm(xy-c,axis=1)-rad)
        sel=err<.0025
        quality=(int(sel.sum()),-float(np.median(err)))
        if best is None or quality>best[0]: best=(quality,sel)
    if best is None or best[0][0]<10:
        return dict(rep,reason='no plausible rim circle')
    q=xy[best[1]]
    a,b,k=np.linalg.lstsq(np.c_[2*q,np.ones(len(q))],(q*q).sum(1),rcond=None)[0]
    rad=float(np.sqrt(max(0,k+a*a+b*b)))
    if not .020<rad<.065: return dict(rep,reason='implausible fitted radius')
    rep.update(xyz=[float(a),float(b),float(ceiling)],rim_radius=rad,rim_inliers=len(q),
               rim_points=len(xy),depth_median_m=float(np.median(z)))
    if prior is not None:
        rep['shift_mm']=float(np.linalg.norm(np.subtract(rep['xyz'],prior['xyz']))*1000)
        if rep['shift_mm']>35 or abs(rad-prior['rim_radius'])>.012:
            return dict(rep,reason='inconsistent views')
    return dict(rep,allowed=True)

for line in sys.stdin:
    args=json.loads(line)
    out=Path(args.pop('out'))
    result=infer(out,**args)
    path=out/('blank_gate.json' if args.get('blank') else 'gate.json')
    path.write_text(json.dumps(result,indent=2,allow_nan=False))
    print('GATE '+json.dumps(result),flush=True)

