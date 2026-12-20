"""Calibrated RGB-D handle measurements. Inputs are pixels, intrinsics, camera
extrinsics, task, starting configuration and relative mechanism dimensions.
No simulator import, labels, joint states, world object coordinates or depth IDs.
"""
import numpy as np
import cv2
from pathlib import Path
import hashlib,json
from scipy.spatial.transform import Rotation as R

def start_angle(fr, closing):
    return (.76 if fr else .505) if closing else 0.

def rot(fr,a):
    return R.from_euler('z' if fr else 'x',-a if fr else a).as_matrix()

def lever(fr):
    # Displacement from pivot to the pinch point in the neutral orientation.
    return np.array([-.090,-.360,.117086]) if fr else np.array([0.,.1050919,.10465165])

def require(ok,reason):
    if not ok: raise ValueError(reason)

def locate(rgb,dep,m,fr,closing,prior=None):
    wrist=prior is not None
    a=start_angle(fr,closing)
    rot0=rot(fr,a)
    cam=np.array(m['world_cam_pos'])
    basis=np.array(m['world_cam_rot'])
    red,green,blue=rgb.astype(np.int16).transpose(2,0,1)
    finite=np.isfinite(dep) & (dep>0)
    if fr:
        valid=(red<40)&(green>red*1.12)&(blue>=green*.98)&(green<58)
    else:
        valid=(red>55)&(red<188)&(blue>red)&(blue-red<14)&(dep>.117)
    y,x=np.nonzero(valid & finite)
    require(len(x)>90,'No visible handle pixels')
    cloud=cam+np.stack(((x-m['cx'])/m['fx'],(m['cy']-y)/m['fy'],-np.ones_like(x)),axis=1)*dep[y,x,None]@basis.T
    if wrist:
        local=(cloud-np.asarray(prior))@rot0
        allowed=np.all(abs(local)<([.047,.042,.202] if fr else [.036,.048,.041]),axis=1)
    else:
        # Working volume relative to the head, shared across both door states.
        dx,dy,dz=(cloud-cam).T
        if fr:allowed=(abs(dx)<.47)&(dy<-.12)&(dy>-.82)&(dz>-.84)&(dz<-.32)
        else:allowed=(abs(dx)<.21)&(dy<-.56)&(dy>-.98)&(dz>-.35)&(dz<-.20)
    pts=cloud[allowed]
    ys,xs=y[allowed],x[allowed]
    require(len(pts)>95,'Insufficient depth returns in workspace')
    if fr:
        # Locate front face of the protruding dark vertical bar. Only the left
        # door is actuated; in the closed pose the two handles are separated in Y.
        u,v,z=(pts@rot0).T
        hi=np.percentile(v,99.8)
        near=(v>hi-.115)
        require(near.sum()>90,'Missing door bar')
        face=(np.percentile(u[near],.3))
        keep=near&(abs(u-face)<.0028)
        require(keep.sum()>90,'Cannot fit a vertical face')
        med=np.median(u[keep])
        lo,hi=np.percentile(v[keep],[.1,99.9])
        low,high=np.percentile(z[keep],[.15,99.85])
        require(.014<hi-lo<.035 and .103<high-low<.30,'Unexpected door bar dimensions')
        # The jaw camera sees a cropped bar. Retain the head height estimate.
        height=prior[2] if wrist else low+.122+.047086
        target=rot0@np.array([med+.011,(lo+hi)/2,height])
        quality=dict(width_m=hi-lo,visible_length_m=high-low)
    else:
        # Upper silver paddle vs lower spout. Keep only the wide upper 18 mm.
        X,Y,Z=pts.T
        ztop=np.percentile(Z,99.95)
        keep=Z>ztop-.018
        require(keep.sum()>75,'Missing faucet paddle')
        left,right=np.percentile(X[keep],[.05,99.95])
        require(.022<right-left<.044,'Unexpected faucet paddle width')
        # Distance between tip envelope extrema and grasp point derived from
        # RoboCasa handle_0.obj at the two starting angles, in the local fixture frame.
        offsets=[.00810569,.01391165] if closing else [.01260140,.01082358]
        target=np.array([(left+right)/2,np.percentile(Y[keep],99.95)-offsets[0],ztop-offsets[1]])
        quality=dict(width_m=right-left,visible_depth_m=float(np.ptp(Y[keep])))
    require(np.isfinite(target).all(),'Invalid RGB-D result')
    if wrist:require(np.linalg.norm(target-prior)<.016,'Head and wrist disagree by over 16 mm')
    rel=(target-cam)@basis
    pix=np.rint([m['cx']-m['fx']*rel[0]/rel[2],m['cy']+m['fy']*rel[1]/rel[2]]).astype(int)
    require(rel[2]<0 and np.all(pix>=0) and np.all(pix<[m['width'],m['height']]),'Projected grasp outside camera FOV')
    mask=np.zeros(dep.shape,np.uint8);mask[ys[keep],xs[keep]]=255
    return target,mask,pix,quality

def measure(folder,fr,closing,prior=None):
    m=json.loads((folder/'capture.json').read_text())
    rgb=cv2.cvtColor(cv2.imread(str(folder/'input.png')),cv2.COLOR_BGR2RGB)
    dep=np.load(folder/'depth.npy')
    for key,arr in [('rgb',rgb),('depth',dep)]:require(hashlib.sha256(arr.tobytes()).hexdigest()==m[key+'_sha256'],'Sensor hash mismatch')
    xyz,mask,pix,quality=locate(rgb,dep,m,fr,closing,prior)
    checks={}
    for key,color,depth in [('blank',np.full_like(rgb,127),dep),('no_depth',rgb,np.full_like(dep,np.nan))]:
        try:locate(color,depth,m,fr,closing,prior)
        except ValueError as e:checks[key]=str(e)
        else:raise RuntimeError('Negative control accepted: '+key)
    overlay=rgb.copy()
    hull=cv2.convexHull(cv2.findNonZero(mask))
    cv2.polylines(overlay,[hull],True,(22,255,166),3,cv2.LINE_AA)
    cv2.circle(overlay,tuple(pix),12,(22,255,166),3,cv2.LINE_AA)
    cv2.drawMarker(overlay,tuple(pix),(255,193,14),cv2.MARKER_CROSS,38,4)
    cv2.imwrite(str(folder/'overlay.png'),overlay[:,:,::-1])
    cv2.imwrite(str(folder/'inliers.png'),mask)
    result=dict(xyz=xyz.tolist(),pix=pix.tolist(),time=m['time'],camera=m['camera'],negative_controls=checks,
            inliers=int(np.count_nonzero(mask)),rgb_sha256=m['rgb_sha256'],depth_sha256=m['depth_sha256'],**quality)
    (folder/'measure.json').write_text(json.dumps(result,indent=2))
    return xyz

