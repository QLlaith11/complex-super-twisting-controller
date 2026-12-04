import numpy as np, math, cmath
from robot import *
rng=np.random.default_rng(7)
# (1) check Delta and delta analytic formulas / bounds on random states
def eta_dot_phi(e,r,s,P,h=1e-6):
    ed=s-P['lam']*e; rd=1j*P['om']*r
    return (phi(e+h*ed,r+h*rd,P)-phi(e-h*ed,r-h*rd,P))/(2*h)
worst_D=0;worst_d=0;viol=0
for _ in range(40000):
    h=rng.uniform(0,1.0); rho=rng.uniform(0,3.0)
    e=h*np.sqrt(rng.uniform())*cmath.exp(1j*rng.uniform(0,6.3)); e=e*(h/abs(e)) if abs(e)>0 else e
    r=P['R']*cmath.exp(1j*rng.uniform(0,6.3)); s=rho*cmath.exp(1j*rng.uniform(0,6.3))
    vm=1j*P['om']*r-P['lam']*e
    Dl=a_fun(e+r,vm+s,r,P)-phi(e,r,P)           # Delta(sigma,eta)
    dl=eta_dot_phi(e,r,s,P)                     # delta
    if rho>0: worst_D=max(worst_D,abs(Dl)/(rho*Kfun(rho,h,P)))
    worst_d=max(worst_d,abs(dl)/Lam(h,rho,P))
print("max |Delta|/(K|sigma|) =",worst_D," max |delta|/Lambda =",worst_d," (both must be <=1)")
# (1b) exact decomposition check: a(z)=phi(eta)+Delta and sigma_dot formula by direct numerical derivative
bb=bgain(P); mx=0
for _ in range(2000):
    p=rng.normal()+1j*rng.normal(); v=rng.normal()+1j*rng.normal(); r=P['R']*cmath.exp(1j*rng.uniform(0,6.3)); u=rng.normal()+1j*rng.normal()
    f=lambda p,v,r:( v, -P['al']*v-P['be']*abs(v)*v-1j*P['Om']*v+bb*u, 1j*P['om']*r)
    sig=lambda p,v,r: v-1j*P['om']*r+P['lam']*(p-r)
    h=1e-6; pd,vd,rd=f(p,v,r)
    num=(sig(p+h*pd,v+h*vd,r+h*rd)-sig(p-h*pd,v-h*vd,r-h*rd))/(2*h)
    pred=a_fun(p,v,r,P)+bb*u
    mx=max(mx,abs(num-pred))
print("max |sigma_dot(numeric)-(a+bu)| =",mx)
