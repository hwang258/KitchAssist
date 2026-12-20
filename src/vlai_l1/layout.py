"""L1 installation measurements and assumptions in metres; no device I/O."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import xml.etree.ElementTree as ET
HERE=Path(__file__).resolve().parent
PKG=HERE/'l1_description'
if not PKG.exists(): PKG=HERE/'sdk/publish/modules/src/l1_description'
URDF=PKG/'l1.urdf'
REV='658f183eb41a2492984c59e35fa67ccc63bd91f7'
def arr(s): return np.fromstring(s,sep=' ')
def fmt(a): return ' '.join(f'{x:.15g}' for x in np.ravel(a))
def pose(p,r):
    t=np.eye(4)
    t[:3,:3]=r
    t[:3,3]=p
    return t
def origin(j):
    o=j.find("origin")
    return pose(arr(o.get("xyz")),Rot.from_euler("xyz",arr(o.get("rpy"))).as_matrix())
def xf(t):
    return dict(pos=fmt(t[:3,3]),quat=fmt(np.roll(Rot.from_matrix(t[:3,:3]).as_quat(),1)))
def cam_at(pos,to):
    z=np.subtract(pos,to)
    z/=np.linalg.norm(z)
    x=np.cross([0,0,1.],z)
    x/=np.linalg.norm(x)
    return pose(pos,np.stack([x,np.cross(z,x),z],axis=1))
CENTRE=np.array([2.91,-1.696,.06358])
LIFT=.4
BASE=pose(CENTRE- [.0086342,1.0917,0],np.diag([-1.,-1.,1.]))
TCP=pose([-.00112964,-.143500,-.01172545],Rot.from_euler('xyz',[-1.5708,-.5236,3.1416]).as_matrix())
WRIST_POS='-.03285226 -.06270358 -.06868279'
WRIST_AXES='-.863216254 -.00000636 .504834329 .4047688 .59760333 .69212173'
GOAL=np.diag([1.,-1.,-1.])
LEFT=[-.22,-.54,.12,1.17,0,0,0]
PARK=[.60,1.6,-.8,1.55,1.1,-.24,-1.1]
SEED=[1.34,.53,-1.33,.99,1.34,-.423,-1.55]
def static(j):
    t=origin(j)
    if j.get('name')=='l1_lift_joint':
        assert 0<=LIFT<=float(j.find('limit').get('upper'))
        t[:3,3]+=t[:3,:3]@arr(j.find("axis").get("xyz"))*LIFT
    return t

def check():
    from scipy.optimize import least_squares
    tree=ET.parse(URDF)
    def j(s):return tree.find(f"joint[@name='l1_{s}']")
    root=BASE@static(j("lift_joint"))
    js=[j('right_joint'+str(i)) for i in range(1,8)]
    axes=[arr(k.find('axis').get('xyz')) for k in js]
    ts=[origin(k) for k in js]
    limits=np.array([[float(k.find('limit').get(a)) for a in ('lower','upper')] for k in js])
    tip=origin(j('right_hand_joint'))@TCP
    def fk(q):
        t=root
        for a,o,b in zip(axes,ts,q):
            t=t@o@pose([0,0,0],Rot.from_rotvec(b*a).as_matrix())
        return t@tip
    print('park',fk(PARK))
    for r in [GOAL, np.diag([-1.,1.,-1.])]:
        print('rotation',np.diag(r))
        for x in [2.739,2.769]:
            for start in [SEED,[1.35,.31,-1.1,.55,1.13,-.54,-1.37],[1.27,.4,1.2,1.0,-1.23,.46,-1.46]]:
                q=np.asarray(start)
                for z in [1.112,.995,1.1]:
                    def loss(q):
                        t=fk(q)
                        return np.r_[t[:3,3]-[x,-2.08,z],.22*Rot.from_matrix(t[:3,:3]@r.T).as_rotvec()]
                    sol=least_squares(loss,q,bounds=(limits[:,0]+.006,limits[:,1]-.006),gtol=1e-9,max_nfev=140)
                    q=sol.x
                    print(x,z,round(np.linalg.norm(sol.fun),5),q.round(3))
                    if np.linalg.norm(sol.fun)>.004:break
if __name__=='__main__': check()

