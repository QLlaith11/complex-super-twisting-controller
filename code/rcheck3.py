import numpy as np, math
rng=np.random.default_rng(11)
def mstar(Gam,e3): return Gam if Gam<2*e3 else 2*math.sqrt(e3*(Gam-e3))
def Vdot(s,nu,Dl,th,kt1,kt2,p1,p3):
    sg=s/abs(s); x=abs(s)**.5; y=abs(nu); chi=np.real(np.conj(sg)*nu); G=p1*kt1-2*p3*kt2
    return (-G*x-p3/x*(2*y**2-chi**2)+p1*np.real(np.conj(sg)*Dl)+2*np.real(np.conj(nu)*th)
            -2*p3*x*np.real(np.conj(sg)*th)-2*p3/x*(np.real(Dl*np.conj(nu))-.5*chi*np.real(np.conj(sg)*Dl)))
sets=0;tests=0;v14=0;v16=0;worst14=-1e9;worst16=-1e9;ratio=[]
for _ in range(4000):
    kt1=rng.uniform(1,200); kt2=rng.uniform(.3,1)*kt1*rng.uniform(.3,1.5)
    p3=rng.uniform(.02,1)*min(kt2,10); p1=2*kt2-p3*kt1
    if p1<=p3**2: continue
    x1=rng.uniform(.3,4); K=rng.uniform(0,10); L=rng.uniform(0,.5*kt2); eps=rng.uniform(.05,.95)
    G=p1*kt1-2*p3*kt2
    Gam=G-2*p3*L-p1*K*x1-(3*p3*K*x1+2*L)**2/(4*(1-eps)*p3)
    if Gam<=0: continue
    sets+=1; lam=0.5*((p1+1)+math.sqrt((p1-1)**2+4*p3**2)); m=mstar(Gam,eps*p3)
    for _ in range(200):
        rho=x1**2*rng.uniform(0.001,1)**rng.choice([1,2,3]); s=math.sqrt(rho)**2*np.exp(1j*rng.uniform(0,6.3))
        ymax=math.sqrt((rng.uniform(.05,5))**2*(1+rho)); nu=ymax*rng.uniform(0,1)*np.exp(1j*rng.uniform(0,6.3))
        Dl=K*rho*np.exp(1j*rng.uniform(0,6.3)); th=L*np.exp(1j*rng.uniform(0,6.3))
        # adversarial: align phases of Delta/theta with sign/nu sometimes
        if rng.uniform()<.5: sg=s/abs(s); Dl=K*rho*sg*rng.choice([1,-1]); th=L*(nu/abs(nu))*rng.choice([1,-1]) if abs(nu)>0 else th
        x=abs(s)**.5; y=abs(nu)
        vd=Vdot(s,nu,Dl,th,kt1,kt2,p1,p3); tests+=1
        b14=-Gam*x-eps*p3*y**2/x; b16=-m*math.sqrt(x*x+y*y)
        worst14=max(worst14,(vd-b14)/(abs(b14)+1e-12)); worst16=max(worst16,(vd-b16)/(abs(b16)+1e-12))
        v14+=vd>b14+1e-9*abs(b14); v16+=vd>b16+1e-9*abs(b16)
print("parameter sets with Gamma>0:",sets,"tests:",tests,"violations (14):",v14,"violations (16 with m*):",v16)
print("worst relative excess (<=0 means bound holds):",worst14,worst16)
