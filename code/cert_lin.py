import numpy as np, math, json
from sim import *
b=2-1j; mu1,mu2=1.709,0.4472
def eta0(e1,e2): return e2-(1j/b)*e1
def cert_lin(k1,k2,r,e1,e2,D=0.0,d0=0.0,eps=.5,alpha_abs=None):
    """alpha = r*kt1 (linear gain kt3). beta=0. returns best over p3"""
    kt1=k1*abs(b);kt2=k2*abs(b);al=r*kt1 if alpha_abs is None else alpha_abs
    nu0=eta0(e1,e2)+b*d0; s0=e1; rho=abs(s0); best=None
    for p3 in np.linspace(1e-3,min(math.sqrt(2*kt2),60),3000):
        p1=2*kt2-p3*kt1
        if p1<=p3**2: continue
        V0=p1*rho+abs(nu0)**2-2*p3*rho**-.5*np.real(np.conj(s0)*nu0)
        c1=1.001*V0;x1=math.sqrt(c1/(p1-p3**2));psib=mu1*x1**2+mu2*x1**4
        h=max(abs(eta0(e1,e2)),psib/.8);L=(2/math.sqrt(5))*h+psib+abs(b)*D
        K=4.05+x1**2;G=p1*kt1-2*p3*kt2
        def Gt(x): return G-2*p3*L-p1*(K-al)*x-((3*p3*K+p3*al)*x+2*L)**2/(4*(1-eps)*p3)
        Gam=min(Gt(0),Gt(x1))
        if best is None or Gam>best['Gam']: best=dict(p3=p3,p1=p1,x1=x1,K=K,L=L,Gam=Gam,al=al)
    return best
e0=(-2-1.5j,4+2j)
if __name__=="__main__":
    out={}
    for r in (0,0.25,1.0):
        rows=[]
        for sc in [0.5,1,2,4,8,16]:
            lo,hi=1.,5e4
            for _ in range(45):
                m=(lo*hi)**.5
                if cert_lin(m,.6*m,r,e0[0]*sc,e0[1]*sc)['Gam']>0: hi=m
                else: lo=m
            rows.append((abs(e0[0]*sc),hi))
        out[r]=rows; 
        sl=np.polyfit(np.log([a for a,_ in rows]),np.log([c for _,c in rows]),1)[0]
        print("r=",r,[(a,round(c,1)) for a,c in rows],"slope",round(sl,2),flush=True)
    json.dump({str(k):v for k,v in out.items()},open('lin_gains.json','w'))
