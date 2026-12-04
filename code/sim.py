import numpy as np, math
b=2-1j; absb=abs(b)
def sgn(s,eps=1e-8):
    a=abs(s); return s/max(a,eps)
def sqs(s):  # |s|^{1/2} sign(s)
    a=abs(s); return 0j if a==0 else s/math.sqrt(a)
def rs(x,eps=1e-8): return x/max(abs(x),eps)
def rsq(x): return 0.0 if x==0 else math.copysign(math.sqrt(abs(x)),x)

def simulate(law,k1,k2,e1,e2,T,dt=1e-5,dist=None,w0=0.0,r=0.0):
    """k1,k2 = |kappa_i| (complex gains), tilde = k*|b|. Returns t, sigma, u arrays"""
    n=int(round(T/dt)); kt1=k1*absb; kt2=k2*absb
    sig=np.empty(n,complex); U=np.empty(n,complex); w=w0
    r2=math.sqrt(2)
    for i in range(n):
        t=i*dt; s=e1
        if law=='cSTA':
            u=-(kt1/b)*sqs(s)+w; wd=-(kt2/b)*sgn(s)
        elif law=='gSTA':
            u=-(kt1/b)*sqs(s)-(r*kt1/b)*s+w; wd=-(kt2/b)*sgn(s)
        elif law=='vSTA':   # vector STA after cancelling b, independent implementation
            ub=-kt1*sqs(s)+w; u=ub/b; wd=-kt2*sgn(s)   # here w is the integral state of the vector STA (already multiplied by b)
        elif law=='cFO':
            u=-(kt1/b)*sgn(s,1e-12); wd=0
        elif law in('rSTAn','rSTAc'):
            k=(kt1/r2,kt2/r2) if law=='rSTAn' else (kt1,kt2)
            ub=-k[0]*complex(rsq(s.real),rsq(s.imag))+w*b
            u=ub/b; wd=-(k[1]/b)*complex(rs(s.real),rs(s.imag))
        elif law=='rFOn':
            ub=-(kt1/r2)*complex(math.copysign(1,s.real),math.copysign(1,s.imag)); u=ub/b; wd=0
        d=dist(t) if dist else 0.0
        sig[i]=s; U[i]=u
        v=u+d
        de1=e1*e1+(4+1j)*e1+e2+b*v; de2=-2*e1-e2+1j*v
        e1+=dt*de1; e2+=dt*de2; w+=dt*wd
    return sig,U

def settle(sig,dt,thr=2e-3):
    idx=np.where(abs(sig)>thr)[0]
    return (idx[-1]+1)*dt if len(idx) else 0.0
def chat(U,dt,ts,off=0.02,win=0.04):
    a=int((ts+off)/dt); bb=int((ts+off+win)/dt)
    if bb>len(U): return float('nan')
    return float(np.max(abs(np.diff(U[a:bb]))))
