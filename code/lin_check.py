import numpy as np, math
rng=np.random.default_rng(1)
def Vf(s,nu,p1,p3): 
    return p1*abs(s)+abs(nu)**2-2*p3*abs(s)**-0.5*np.real(np.conj(s)*nu)
worst=0
for _ in range(20000):
    k1,k2,al=rng.uniform(.5,5,3); be=rng.uniform(0,3)
    p3=rng.uniform(.05,1); p1=2*k2-p3*k1
    if p1<=p3**2: continue
    s=(rng.normal()+1j*rng.normal())*rng.uniform(.1,3); nu=rng.normal()+1j*rng.normal()
    Dl=(rng.normal()+1j*rng.normal()); th=(rng.normal()+1j*rng.normal())
    sg=s/abs(s); x=abs(s)**.5
    sd=-k1*x*sg-al*s+nu+Dl*abs(s)*0.3
    Dl=Dl*abs(s)*0.3
    nud=-k2*sg-be*s+th
    h=1e-7
    num=(Vf(s+h*sd,nu+h*nud,p1,p3)-Vf(s-h*sd,nu-h*nud,p1,p3))/(2*h)
    y=abs(nu); chi=np.real(np.conj(sg)*nu); G=p1*k1-2*p3*k2
    f=(-G*x-p3/x*(2*y**2-chi**2)+p1*np.real(np.conj(sg)*Dl)+2*np.real(np.conj(nu)*th)
       -2*p3*x*np.real(np.conj(sg)*th)-2*p3/x*(np.real(Dl*np.conj(nu))-.5*chi*np.real(np.conj(sg)*Dl)))
    f+=-p1*al*x**2-2*be*x**2*chi+p3*al*x*chi+2*p3*be*x**3
    worst=max(worst,abs(num-f)/(1+abs(num)))
print("max rel err of extended Vdot formula:",worst)
