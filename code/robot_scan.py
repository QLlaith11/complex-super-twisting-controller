import numpy as np, math
from robot import *
def mingain(Pm,p0,v0,mode='const',ratio=.6,hi0=2e5):
    e0,s0,nu0=init(Pm,p0,v0)
    f=(lambda k:cert_const(k,ratio*k,Pm,e0,s0,nu0)['Gam']>0) if mode=='const' else (lambda k:env_cert(k,ratio*k,Pm,e0,s0,nu0) is not None)
    lo,hi=0.5,hi0
    if not f(hi): return None
    for _ in range(30):
        m=(lo*hi)**.5
        if f(m): hi=m
        else: lo=m
    return hi
if __name__=="__main__":
    for om,R,lam,p0 in [(2,.5,8,.2+.1j),(1,.5,3,.4+.05j),(1,.5,2,.45+.02j),(1,.3,2,.28+.01j),(0.5,.3,2,.29+.01j),(1,.3,1,.29+0j)]:
        Pm=dict(P); Pm.update(om=om,R=R,lam=lam)
        k=mingain(Pm,p0,0j); e0,s0,nu0=init(Pm,p0,0j)
        print(f"om={om} R={R} lam={lam} p0={p0}: |s0|={abs(s0):.2f} |nu0|={abs(nu0):.2f} min|k1|={k}",flush=True)
