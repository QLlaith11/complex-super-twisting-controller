import numpy as np, json, math
from sim import *
b=2-1j
mu1,mu2=1.709,0.4472
def eta0(e1,e2): return e2-(1j/b)*e1
def cert(k1,k2,e1,e2,D=0.0,d0=0.0,w0=0.0,tmin=False):
    kt1=k1*abs(b); kt2=k2*abs(b); nu0=b*w0+eta0(e1,e2)+b*d0; s0=e1; rho=abs(s0)
    best=None
    for p3 in np.linspace(1e-3,min(math.sqrt(2*kt2),60),4000):
        p1=2*kt2-p3*kt1
        if p1<=p3**2: continue
        V0=p1*rho+abs(nu0)**2-2*p3*rho**-.5*np.real(np.conj(s0)*nu0)
        c1=1.001*V0; x1=math.sqrt(c1/(p1-p3**2)); psib=mu1*x1**2+mu2*x1**4
        h=max(abs(eta0(e1,e2)),psib/.8); L=(2/math.sqrt(5))*h+psib+abs(b)*D
        K=4.05+x1**2; G=p1*kt1-2*p3*kt2
        lam=0.5*((p1+1)+math.sqrt((p1-1)**2+4*p3**2))
        for eps in (np.linspace(.05,.95,19) if tmin else (.5,)):
            Gam=G-2*p3*L-p1*K*x1-(3*p3*K*x1+2*L)**2/(4*(1-eps)*p3)
            key=((-(2*math.sqrt(lam*V0)/min(Gam,eps*p3)) if Gam>0 else -1e30) if tmin else Gam)
            if best is None or key>best['key']:
                best=dict(key=key,p3=p3,p1=p1,c1=c1,x1=x1,h=h,L=L,K=K,Gam=Gam,V0=V0,eps=eps,
                          T=(2*math.sqrt(lam*V0)/min(Gam,eps*p3) if Gam>0 else None))
    return best
if __name__=="__main__":
    e0=(-2-1.5j,4+2j)
    out={}
    out['t1a']=cert(50,30,*e0); out['t1b']=cert(50,30,e0[0]*2,e0[1]*2)
    out['t1a_T']=cert(50,30,*e0,tmin=True)
    D=1.5*math.sqrt(149); d0=1.5j
    out['dist50']=cert(50,30,*e0,D=D,d0=d0)
    lo,hi=1.,5000.
    for _ in range(40):
        m=(lo*hi)**.5
        if cert(m,.6*m,*e0,D=D,d0=d0)['Gam']>0: hi=m
        else: lo=m
    out['dist_min']=hi
    out['dist150']=cert(150,90,*e0,D=D,d0=d0)
    for k,v in out.items(): print(k,v if not isinstance(v,dict) else {a:(round(float(c),4) if c is not None else None) for a,c in v.items()})
    json.dump({k:(v if not isinstance(v,dict) else {a:(float(c) if c is not None else None) for a,c in v.items()}) for k,v in out.items()},open('nums.json','w'))
