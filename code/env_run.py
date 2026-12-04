import numpy as np, json, math, time
from env import *
from sim import *
e0=(-2-1.5j,4+2j)
rows=[]
t0=time.time()
for sc in [0.5,1,2,4,8,16]:
    lo,hi=1.,5e4
    for _ in range(30):
        m=(lo*hi)**.5
        if env_cert(m,.6*m,e0[0]*sc,e0[1]*sc) is not None: hi=m
        else: lo=m
    rows.append((abs(e0[0]*sc),hi)); print(rows[-1],round(time.time()-t0),flush=True)
json.dump(rows,open('env_gains.json','w'))
old=json.load(open('gains.json'))
print("ratio old/new:",[round(o[1]/r[1],2) for o,r in zip(old,rows)])
print("slope",np.polyfit(np.log([r[0] for r in rows]),np.log([r[1] for r in rows]),1)[0])
