"""Inspect initial contacts and cost on an isolated copy. No rollout is modified."""
import mujoco as mj
import numpy as np
import sys,time
from pathlib import Path
folder=Path(sys.argv[1])
m=mj.MjModel.from_xml_path(str(folder/'fridge_scene.xml'))
d=mj.MjData(m)
s=np.load(folder/'init_state.npz')
d.qpos[:]=s['qpos']
d.ctrl[:]=s['ctrl']
mj.mj_forward(m,d)
print(m.ngeom,m.nv,d.ncon,d.nefc)
from collections import Counter
print(Counter((m.geom(k.geom1).name,m.geom(k.geom2).name) for k in d.contact).most_common(10))
t=time.time()
for i in range(100):
    d.ctrl[:7]=d.qfrc_bias[:7]
    d.ctrl[8:15]=d.qfrc_bias[9:16]
    mj.mj_step(m,d)
print(d.ncon,d.nefc,time.time()-t,d.solver_niter[:5],d.solver_nnz[:4])

