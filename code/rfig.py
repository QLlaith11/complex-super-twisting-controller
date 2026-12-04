import numpy as np, math, json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from robot_sim import *
plt.rcParams.update({'font.size':8,'font.family':'serif'})
p0=0.4+0.05j; T=0.6
runs={lw:sim_robot(lw,40,24,P,p0,0j,T) for lw in ['cSTA','cFO','mSTA']}
fig,ax=plt.subplots(1,3,figsize=(7.2,2.4))
th=np.linspace(0,2*np.pi,200); ax[0].plot(P['R']*np.cos(th),P['R']*np.sin(th),'k--',lw=.6,label='path')
# longer run for path convergence
rl=sim_robot('cSTA',40,24,P,p0,0j,3.0,stride=100)
ax[0].plot(rl['P'].real,rl['P'].imag,'C0',lw=.9,label='tip (STA)'); ax[0].plot([p0.real],[p0.imag],'C0o',ms=3)
ax[0].set_aspect('equal'); ax[0].set_xlabel('x [m]'); ax[0].set_ylabel('y [m]'); ax[0].legend(fontsize=6,loc='lower left'); ax[0].set_title('(a) tip path, 3 s',fontsize=8)
t=np.arange(len(runs['cSTA']['sig']))*1e-5*10*1e3
for lw,c,l in [('cSTA','C0','complex STA'),('cFO','C1','complex first-order'),('mSTA','C3','STA, phase ignored')]:
    ax[1].semilogy(t,abs(runs[lw]['sig'])+1e-12,c,lw=.8,label=l)
ax[1].set_ylim(1e-8,2);ax[1].set_xlabel('t [ms]');ax[1].set_ylabel('$|\\sigma|$ [m/s]');ax[1].legend(fontsize=6);ax[1].set_title('(b) switching function',fontsize=8)
a=int(0.3/1e-4); bb=a+200
ax[2].plot(t[a:bb]-t[a],runs['cFO']['U'][a:bb].real,'C1',lw=.7,label='first-order'); ax[2].plot(t[a:bb]-t[a],runs['cSTA']['U'][a:bb].real,'C0',lw=1.2,label='STA')
ax[2].set_xlabel('t [ms] (from 300 ms)');ax[2].set_ylabel('Re $u$ [m/s$^2$]');ax[2].legend(fontsize=6);ax[2].set_title('(c) control after settling',fontsize=8)
plt.tight_layout(); plt.savefig('fig2.pdf'); plt.savefig('fig2.png',dpi=130)
print(abs(runs['cFO']['U'][a:bb].real).max(), abs(runs['cSTA']['U'][a:bb].real).max())
