import numpy as np, math
from scipy.integrate import solve_ivp
b=2-1j; ab=abs(b); mu1,mu2=1.709,0.4472
def eta0(e1,e2): return e2-(1j/b)*e1
def rate(Gam,e3):  # improved decay constant m(Gam), e3=eps*p3
    if Gam<=0: return 0.0
    return Gam if Gam<2*e3 else 2*math.sqrt(e3*(Gam-e3))
def env_cert(k1,k2,e1,e2,D=0.0,d0=0.0,eps=.5,p3s=None,slack=1e-3,full=False):
    kt1=k1*ab;kt2=k2*ab;nu0=eta0(e1,e2)+b*d0;s0=e1;rho=abs(s0)
    best=None
    if p3s is None: p3s=np.geomspace(0.02,min(math.sqrt(2*kt2),30),36)
    for p3 in p3s:
        p1=2*kt2-p3*kt1
        if p1<=p3**2: continue
        V0=p1*rho+abs(nu0)**2-2*p3*rho**-.5*np.real(np.conj(s0)*nu0)
        lam=0.5*((p1+1)+math.sqrt((p1-1)**2+4*p3**2)); G=p1*kt1-2*p3*kt2
        q=math.sqrt(p1-p3**2)
        def parts(E,H):
            xE=max(E,0)/q; psib=mu1*xE**2+mu2*xE**4
            L=(2/math.sqrt(5))*H+psib+ab*D; K=4.05+xE**2
            Gam=G-2*p3*L-p1*K*xE-(3*p3*K*xE+2*L)**2/(4*(1-eps)*p3)
            return xE,psib,Gam
        def rhs(t,y):
            E,H=y; xE,psib,Gam=parts(E,H)
            return [-rate(Gam,eps*p3)/(2*math.sqrt(lam)), -0.8*H+psib]
        def evG(t,y): return parts(*y)[2]
        evG.terminal=True; evG.direction=-1
        def evE(t,y): return y[0]
        evE.terminal=True; evE.direction=-1
        y0=[math.sqrt(V0)*(1+slack),abs(eta0(e1,e2))*(1+slack)+1e-9]
        if parts(*y0)[2]<=0: continue
        sol=solve_ivp(rhs,[0,1e4],y0,events=[evG,evE],rtol=1e-8,atol=1e-10,dense_output=True)
        okk=(len(sol.t_events[1])>0)
        if okk:
            T=sol.t_events[1][0]
            if best is None or T<best['T']: best=dict(p3=p3,T=T,sol=sol if full else None,V0=V0,lam=lam,q=q)
    return best
if __name__=="__main__":
    import sys
    e0=(-2-1.5j,4+2j)
    print(env_cert(50,30,*e0))
    print(env_cert(50,30,e0[0]*2,e0[1]*2))
