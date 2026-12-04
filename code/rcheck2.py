import numpy as np, math, cmath
from robot import *
from robot_sim import sgn,sqs
def validate(k1,k2,p0,D=0.0,dist=None,d0=0.0,T=2.0,dt=1e-5):
    e0,s0,nu0=init(P,p0,0j,0.0,d0)
    en=env_cert(k1,k2,P,e0,s0,nu0,D=D,full=True); c=cert_const(k1,k2,P,e0,s0,nu0,D=D)
    b=bgain(P); kt1=k1*abs(b); kt2=k2*abs(b); p3=en['p3']; p1=2*kt2-p3*kt1; sol=en['sol']
    p=p0; v=0j; r=P['R']+0j; w=0j; rot=cmath.exp(1j*P['om']*dt)
    mE=-1e9;mH=-1e9;mK=0;mL=0; phi_prev=None
    for i in range(int(T/dt)):
        t=i*dt; e=p-r; s=v-1j*P['om']*r+P['lam']*e; d=dist(t) if dist else 0.0
        nu=b*w+phi(e,r,P)+b*d
        V=p1*abs(s)+abs(nu)**2-(2*p3*np.real(np.conj(s)*nu)/abs(s)**.5 if abs(s)>0 else 0)
        ph=phi(e,r,P)
        if phi_prev is not None and abs(s)>1e-12:
            dl=(ph-phi_prev)/dt; mL=max(mL,abs(dl))
        phi_prev=ph
        if abs(s)>1e-12: mK=max(mK,abs(a_fun(p,v,r,P)-ph)/abs(s))
        if i%50==0:
            E,H=sol.sol(min(t,sol.t[-1])); mE=max(mE,math.sqrt(max(V,0))-E); mH=max(mH,abs(e)-H)
        u=-(kt1/b)*sqs(s)+w; wd=-(kt2/b)*sgn(s)
        vd=-P['al']*v-P['be']*abs(v)*v-1j*P['Om']*v+b*(u+d)
        p+=dt*v; v+=dt*vd; w+=dt*wd; r*=rot
    return dict(Tenv=en['T'],Tconst=Tconst(k1,k2,P,e0,s0,nu0,D=D),maxsqrtV_minus_E=mE,max_e_minus_H=mH,
                maxK_obs=mK,K_cert=c['K'],maxdelta_obs=mL,L_cert_minus_bD=c['L']-abs(b)*D)
print("A:",validate(40,24,0.4+0.05j,T=0.55))
dd=lambda t:0.5*(math.sin(4*t)+1j*math.cos(3*t))
print("C:",validate(40,24,0.4+0.05j,D=2.0,dist=dd,d0=0.5j,T=0.50))
