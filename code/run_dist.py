import numpy as np, json, math
from final_nums import cert
from sim import *
e0=(-2-1.5j,4+2j); D=1.5*math.sqrt(149)
d=lambda t:1.5*(math.sin(10*t)+1j*math.cos(7*t))
print("D",D)
print("50/30 certificate with D:",cert(50,30,*e0,D=D,d0=1.5j)['Gam'])
lo,hi=1.0,5000.0
for _ in range(40):
    mid=(lo*hi)**.5
    if cert(mid,.6*mid,*e0,D=D,d0=1.5j)['Gam']>0: hi=mid
    else: lo=mid
print("min certified k1 with dist:",hi, .6*hi)
for k1 in (100,150):
    c=cert(k1,.6*k1,*e0,D=D,d0=1.5j); print(k1,c['Gam'],c['L'],c['x1'],c['h'])
K1,K2=150,90
c=cert(K1,K2,*e0,D=D,d0=1.5j); print(c)
out={}
for lw,kk in [('cSTA',(K1,K2)),('cFO',(K1,K2)),('rSTAc',(K1,K2)),('rSTAn',(K1,K2))]:
    s,U=simulate(lw,kk[0],kk[1],*e0,0.4,1e-5,dist=d)
    ts=settle(s,1e-5)*1e3
    # tracking error of total input vs -a/b-d near the end : need e; recompute metric via sigma only
    tail=abs(s[int(0.3/1e-5):])
    out[lw]=dict(ts=ts,maxtail=float(tail.max()),chat=chat(U,1e-5,ts/1e3) if ts<340 else None)
    print(lw,out[lw],flush=True)
# undisturbed-design gains under disturbance (50/30)
s,U=simulate('cSTA',50,30,*e0,0.4,1e-5,dist=d); print('cSTA 50/30 w/dist: tail max',abs(s[int(.3/1e-5):]).max(),settle(s,1e-5)*1e3)
json.dump(out,open('dist.json','w'))
