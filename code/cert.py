import numpy as np
b=2-1j
absb=abs(b)
e0=(-2-1.5j, 4+2j)
def eta0(e1,e2): return e2-(1j/b)*e1
def cert(k1,k2,e1=e0[0],e2=e0[1],D=0.0,mu1=1.709,mu2=0.4472,w0=0.0,full=False):
    kt1=k1*absb; kt2=k2*absb
    nu0=b*w0+eta0(e1,e2); s0=e1
    best=None
    for p3 in np.linspace(1e-3,min(np.sqrt(2*kt2/ (1+1e-9)),60),6000):
        p1=2*kt2-p3*kt1
        if p1<=p3**2: continue
        rho=abs(s0)
        V0=p1*rho+abs(nu0)**2-2*p3*rho**-0.5*np.real(np.conj(s0)*nu0)
        c1=1.001*V0; x1=np.sqrt(c1/(p1-p3**2))
        psib=mu1*x1**2+mu2*x1**4
        h=max(abs(eta0(e1,e2)),psib/0.8)
        L=(2/np.sqrt(5))*h+psib+absb*D
        K=4.05+x1**2
        G=p1*kt1-2*p3*kt2
        for eps in (0.5,):
            Gam=G-2*p3*L-p1*K*x1-(3*p3*K*x1+2*L)**2/(4*(1-eps)*p3)
            if best is None or Gam>best['Gam']:
                best=dict(p3=p3,p1=p1,c1=c1,x1=x1,h=h,L=L,K=K,Gam=Gam,V0=V0,eps=eps)
    return best
if __name__=="__main__":
    print("old mu1:",cert(50,30,mu1=4.244))
    print("old mu1 doubled:",cert(50,30,e1=-4-3j,e2=8+4j,mu1=4.244))
    print("new mu1:",cert(50,30))
    print("new doubled:",cert(50,30,e1=-4-3j,e2=8+4j))
