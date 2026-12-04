import numpy as np, math
from scipy.integrate import solve_ivp
# ---- plant parameters (operational-space model of a planar arm tip) ----
P=dict(k=2.0,th=0.7,al=2.0,be=0.5,Om=1.5,R=0.5,om=1.0,lam=3.0)
def bgain(P): return P['k']*np.exp(1j*P['th'])
def a_fun(p,v,r,P):  # drift a(z)=c f(z)
    al,be,Om,om,lam=P['al'],P['be'],P['Om'],P['om'],P['lam']
    return (lam-al-1j*Om)*v-be*abs(v)*v+(om**2-1j*om*lam)*r
def phi(e,r,P):
    vm=1j*P['om']*r-P['lam']*e
    return a_fun(e+r,vm,r,P)
cK0=lambda P:abs(P['lam']-P['al']-1j*P['Om'])
def Kfun(rho,h,P): return cK0(P)+P['be']*(2*(P['om']*P['R']+P['lam']*h)+rho)
def Lam(h,rho,P):
    al,be,Om,om,lam,R=P['al'],P['be'],P['Om'],P['om'],P['lam'],P['R']
    return (om**2*R*math.sqrt((om+Om)**2+al**2)+cK0(P)*lam*(lam*h+rho)
            +2*be*(om*R+lam*h)*(om**2*R+lam*rho+lam**2*h))
def init(P,p0,v0,w0=0.0,d0=0.0):
    r0=P['R']+0j; e0=p0-r0; b=bgain(P)
    s0=v0-1j*P['om']*r0+P['lam']*e0
    nu0=b*w0+phi(e0,r0,P)+b*d0
    return e0,s0,nu0
def vfun(p1,p3,kt1,kt2,s0,nu0):
    rho=abs(s0); return p1*rho+abs(nu0)**2-2*p3*rho**-.5*np.real(np.conj(s0)*nu0)
def cert_const(k1,k2,P,e0,s0,nu0,D=0.0,eps=.5,grid=None):
    b=bgain(P); kt1=k1*abs(b); kt2=k2*abs(b); best=None
    for p3 in (np.geomspace(0.02,min(math.sqrt(2*kt2),40),120) if grid is None else grid):
        p1=2*kt2-p3*kt1
        if p1<=p3**2: continue
        V0=vfun(p1,p3,kt1,kt2,s0,nu0); c1=1.001*V0; x1=math.sqrt(c1/(p1-p3**2))
        h=max(abs(e0),x1**2/P['lam']); L=Lam(h,x1**2,P)+abs(b)*D; K=Kfun(x1**2,h,P)
        G=p1*kt1-2*p3*kt2
        Gam=G-2*p3*L-p1*K*x1-(3*p3*K*x1+2*L)**2/(4*(1-eps)*p3)
        if best is None or Gam>best['Gam']: best=dict(p3=p3,p1=p1,c1=c1,x1=x1,h=h,L=L,K=K,Gam=Gam,V0=V0)
    return best
def rate(Gam,e3):
    if Gam<=0: return 0.0
    return Gam if Gam<2*e3 else 2*math.sqrt(e3*(Gam-e3))
def Tconst(k1,k2,P,e0,s0,nu0,D=0.0,use_mstar=True):
    b=bgain(P); kt1=k1*abs(b); kt2=k2*abs(b); best=None
    for p3 in np.geomspace(0.02,min(math.sqrt(2*kt2),40),120):
        p1=2*kt2-p3*kt1
        if p1<=p3**2: continue
        V0=vfun(p1,p3,kt1,kt2,s0,nu0); lam=0.5*((p1+1)+math.sqrt((p1-1)**2+4*p3**2))
        c1=1.001*V0; x1=math.sqrt(c1/(p1-p3**2)); h=max(abs(e0),x1**2/P['lam'])
        L=Lam(h,x1**2,P)+abs(b)*D; K=Kfun(x1**2,h,P); G=p1*kt1-2*p3*kt2
        for eps in np.linspace(.05,.95,19):
            Gam=G-2*p3*L-p1*K*x1-(3*p3*K*x1+2*L)**2/(4*(1-eps)*p3); m=rate(Gam,eps*p3) if use_mstar else (min(Gam,eps*p3) if Gam>0 else 0.0)
            if m>0:
                T=2*math.sqrt(lam*V0)/m
                if best is None or T<best: best=T
    return best
def env_cert(k1,k2,P,e0,s0,nu0,D=0.0,eps=.5,slack=1e-3,full=False):
    b=bgain(P); kt1=k1*abs(b); kt2=k2*abs(b); best=None
    for p3 in np.geomspace(0.02,min(math.sqrt(2*kt2),40),48):
        p1=2*kt2-p3*kt1
        if p1<=p3**2: continue
        V0=vfun(p1,p3,kt1,kt2,s0,nu0); lamM=0.5*((p1+1)+math.sqrt((p1-1)**2+4*p3**2))
        G=p1*kt1-2*p3*kt2; q=math.sqrt(p1-p3**2)
        def parts(E,H):
            xE=max(E,0)/q; L=Lam(H,xE**2,P)+abs(b)*D; K=Kfun(xE**2,H,P)
            return xE,L,G-2*p3*L-p1*K*xE-(3*p3*K*xE+2*L)**2/(4*(1-eps)*p3)
        def rhs(t,y):
            E,H=y; xE,L,Gam=parts(E,H); return [-rate(Gam,eps*p3)/(2*math.sqrt(lamM)),-P['lam']*H+xE**2]
        evG=lambda t,y: parts(*y)[2]; evG.terminal=True; evG.direction=-1
        evE=lambda t,y: y[0]; evE.terminal=True; evE.direction=-1
        y0=[math.sqrt(V0)*(1+slack)+slack,abs(e0)*(1+slack)+slack]
        if parts(*y0)[2]<=0: continue
        sol=solve_ivp(rhs,[0,1e4],y0,events=[evG,evE],rtol=1e-8,atol=1e-10,dense_output=True)
        if len(sol.t_events[1])>0:
            T=sol.t_events[1][0]
            if best is None or T<best['T']: best=dict(p3=p3,T=T,sol=sol if full else None,V0=V0)
    return best
if __name__=="__main__":
    p0=0.2+0.1j; v0=0j
    e0,s0,nu0=init(P,p0,v0)
    print("e0",e0,"sigma0",s0,abs(s0),"nu0",nu0,abs(nu0))
    for k1,k2 in [(20,12),(50,30),(100,60),(200,120)]:
        c=cert_const(k1,k2,P,e0,s0,nu0); print(k1,k2,{a:round(float(v),3) for a,v in c.items()})
