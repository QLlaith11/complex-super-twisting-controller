import numpy as np, math, cmath
from robot import *
def sgn(s,eps=1e-9):
    a=abs(s); return s/max(a,eps)
def sqs(s):
    a=abs(s); return 0j if a==0 else s/math.sqrt(a)
def rs(x,eps=1e-9): return x/max(abs(x),eps)
def rsq(x): return 0.0 if x==0 else math.copysign(math.sqrt(abs(x)),x)
def sim_robot(law,k1,k2,Pm,p0,v0,T,dt=1e-5,dist=None,w0=0.0,stride=10):
    b=bgain(Pm); ab=abs(b); kt1=k1*ab; kt2=k2*ab; r2=math.sqrt(2)
    al,be,Om,om,lam,R=Pm['al'],Pm['be'],Pm['Om'],Pm['om'],Pm['lam'],Pm['R']
    n=int(round(T/dt)); p=p0; v=v0; r=R+0j; w=w0; rot=cmath.exp(1j*om*dt)
    N=n//stride; sig=np.empty(N,complex); U=np.empty(N,complex); E=np.empty(N,complex); Pp=np.empty(N,complex)
    Ufull_diff=0.0; uprev=None; chat_max=[]  # per-step |du| stored coarsely
    du=np.empty(n,float)
    for i in range(n):
        s=v-1j*om*r+lam*(p-r)
        if law=='cSTA':
            u=-(kt1/b)*sqs(s)+w; wd=-(kt2/b)*sgn(s)
        elif law=='mSTA':   # gains with phase 0 (ignores arg b)
            u=-k1*sqs(s)+w; wd=-k2*sgn(s)
        elif law=='cFO':
            u=-(kt1/b)*sgn(s,1e-14); wd=0
        elif law in('rSTAn','rSTAc'):
            kk=(kt1/r2,kt2/r2) if law=='rSTAn' else (kt1,kt2)
            ub=-kk[0]*complex(rsq(s.real),rsq(s.imag))+w*b; u=ub/b; wd=-(kk[1]/b)*complex(rs(s.real),rs(s.imag))
        elif law=='rFOn':
            u=(-(kt1/r2)*complex(math.copysign(1,s.real),math.copysign(1,s.imag)))/b; wd=0
        d=dist(i*dt) if dist else 0.0
        if uprev is not None: du[i]=abs(u-uprev)
        else: du[i]=0.0
        uprev=u
        if i%stride==0:
            j=i//stride; sig[j]=s; U[j]=u; E[j]=p-r; Pp[j]=p
        vdot=-al*v-be*abs(v)*v-1j*Om*v+b*(u+d)
        p+=dt*v; v+=dt*vdot; w+=dt*wd; r*=rot
    return dict(sig=sig,U=U,E=E,P=Pp,du=du,dt=dt,stride=stride)
def settle_sig(res,thr=1e-3):
    idx=np.where(abs(res['sig'])>thr)[0]; return (idx[-1]+1)*res['dt']*res['stride'] if len(idx) else 0.0
def settle_err(res,thr=1e-3):
    idx=np.where(abs(res['E'])>thr)[0]; return (idx[-1]+1)*res['dt']*res['stride'] if len(idx) else 0.0
def chat_after(res,ts,off=0.1,win=0.1):
    dt=res['dt']; a=int((ts+off)/dt); bb=int((ts+off+win)/dt)
    if bb>len(res['du']): return float('nan')
    return float(res['du'][a:bb].max())
