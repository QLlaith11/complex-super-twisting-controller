import numpy as np, json
from cert import cert
from sim import *
e0=(-2-1.5j,4+2j)
def ok(k1,sc,D=0.0):
    c=cert(k1,0.6*k1,e0[0]*sc,e0[1]*sc,D=D); return c['Gam']>0
rows=[]
for sc in [0.5,1,2,4,8,16]:
    lo,hi=1.0,5000.0
    for _ in range(40):
        mid=(lo*hi)**0.5
        if ok(mid,sc): hi=mid
        else: lo=mid
    k1=hi; s,U=simulate('cSTA',1.02*k1,0.6*1.02*k1,e0[0]*sc,e0[1]*sc,0.6)
    ts=settle(s,1e-5)*1e3
    rows.append((abs(e0[0]*sc),k1,0.6*k1,ts)); print(rows[-1],flush=True)
json.dump(rows,open('gains.json','w'))
