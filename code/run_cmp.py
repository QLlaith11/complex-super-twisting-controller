import numpy as np, json
from sim import *
e0=(-2-1.5j,4+2j); T=0.6; dt=1e-5
scales=[0.25,0.5,1,2,4]
laws=['cSTA','cFO','rSTAn','rSTAc','rFOn']
res={}
for sc in scales:
    row={}
    for lw in laws:
        s,U=simulate(lw,50,30,e0[0]*sc,e0[1]*sc,T,dt)
        ts=settle(s,dt); row[lw]=(ts*1e3,chat(U,dt,ts))
        if lw=='cSTA': sC,UC=s,U
    sv,Uv=simulate('vSTA',50,30,e0[0]*sc,e0[1]*sc,T,dt)
    row['diff_vSTA']=float(np.max(abs(sv-sC)))
    res[abs(e0[0]*sc)]=row
    print(abs(e0[0]*sc),{k:(tuple(round(x,6) for x in v) if isinstance(v,tuple) else v) for k,v in row.items()})
json.dump({str(k):v for k,v in res.items()},open('cmp.json','w'))
