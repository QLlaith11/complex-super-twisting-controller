import numpy as np, json, math
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sim import *
plt.rcParams.update({'font.size':8,'font.family':'serif'})
e0=(-2-1.5j,4+2j); dt=1e-5
d=lambda t:1.5*(math.sin(10*t)+1j*math.cos(7*t))
fig,ax=plt.subplots(1,3,figsize=(7.2,2.3))
t=np.arange(int(round(0.15/dt)))*dt*1e3
for lw,c,l in [('cSTA','C0','complex STA'),('cFO','C1','complex first-order')]:
    s,U=simulate(lw,50,30,*e0,0.15,dt); ax[0].semilogy(t,abs(s)+1e-12,c,lw=.8,label=l)
ax[0].set_ylim(1e-8,3);ax[0].set_xlabel('t [ms]');ax[0].set_ylabel('$|\\sigma|$');ax[0].legend(fontsize=6);ax[0].set_title('(a) no disturbance',fontsize=8)
t=np.arange(int(round(0.1/dt)))*dt*1e3
for lw,c,l in [('cSTA','C0','complex STA'),('rSTAc','C2','real STA (channel-matched)'),('cFO','C1','complex first-order')]:
    s,U=simulate(lw,150,90,*e0,0.1,dt,dist=d); ax[1].semilogy(t,abs(s)+1e-12,c,lw=.8,label=l)
ax[1].set_ylim(1e-8,3);ax[1].set_xlabel('t [ms]');ax[1].set_title('(b) with disturbance',fontsize=8);ax[1].legend(fontsize=6)
g=json.load(open('gains.json')); g=np.array([[r[0],r[1]] for r in g])
ge=json.load(open('env_gains.json')); ge=np.array(ge); ax[2].loglog(g[:,0],g[:,1],'o-',ms=3,lw=.8,label='Thm. 1'); ax[2].loglog(ge[:,0],ge[:,1],'s-',ms=3,lw=.8,label='Thm. 2'); ax[2].legend(fontsize=6); ax[2].set_xticks([1.25,2.5,5,10,20,40]); ax[2].set_xticklabels(['1.25','2.5','5','10','20','40'],fontsize=6); ax[2].minorticks_off(); ax[2].axhline(50,ls='--',c='gray',lw=.7)
ax[2].set_xlabel('$|\\sigma(0)|$');ax[2].set_ylabel('smallest certified $|\\kappa_1|$');ax[2].set_title('(c) certified gains',fontsize=8)
plt.tight_layout();plt.savefig('fig1.pdf');plt.savefig('fig1.png',dpi=150)
sl=np.polyfit(np.log(g[:,0]),np.log(g[:,1]),1)[0];print('slope',sl)
