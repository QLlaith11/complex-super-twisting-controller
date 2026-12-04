import numpy as np, math, json, time
from robot import *
from robot_scan import mingain
out={}
dd=lambda t:0.5*(math.sin(4*t)+1j*math.cos(3*t)); D=0.5*math.sqrt(16+9)  # |ddot|<=0.5*sqrt(16cos^2+9sin^2)<=2.0
D=2.0; d0=0.5j
rows=[]
for tag,p0,Dd,dz in [("A: e0=-0.1+0.05j, D=0",0.4+0.05j,0.0,0.0),("B: e0=-0.3+0.1j, D=0",0.2+0.1j,0.0,0.0),("C: e0=-0.1+0.05j, D=2",0.4+0.05j,D,d0)]:
    e0,s0,nu0=init(P,p0,0j,0.0,dz)
    c=cert_const(40,24,P,e0,s0,nu0,D=Dd); T1=Tconst(40,24,P,e0,s0,nu0,D=Dd); en=env_cert(40,24,P,e0,s0,nu0,D=Dd)
    r=dict(tag=tag,s0=abs(s0),nu0=abs(nu0),**{k:float(v) for k,v in c.items()},T1=T1,T2=(en['T'] if en else None))
    rows.append(r); print(r,flush=True)
out['cert']=rows
# min gains vs radial offset
g=[]
for d0_ in [0.025,0.05,0.1,0.2,0.4,0.8]:
    p0=P['R']-d0_+0j; e0,s0,nu0=init(P,p0,0j)
    k1=mingain(P,p0,0j,'const'); k2=mingain(P,p0,0j,'env')
    g.append((d0_,abs(s0),k1,k2)); print(g[-1],flush=True)
out['gains']=g
b=json.dump(out,open('rexp1.json','w'),default=float)
print("slopes",[np.polyfit(np.log([r[1] for r in g]),np.log([r[j] for r in g]),1)[0] for j in (2,3)])
