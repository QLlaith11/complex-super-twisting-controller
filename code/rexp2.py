import numpy as np, math, json
from robot_sim import *
out={}
p0=0.4+0.05j
laws=['cSTA','cFO','rSTAn','rSTAc','mSTA','rFOn']
T=6.0
res_main={}
for lw in laws:
    r=sim_robot(lw,40,24,P,p0,0j,T)
    ts=settle_sig(r); te=settle_err(r)
    idx=int(ts/(r['dt']*r['stride']))+1
    emax=float(abs(r['E'][idx:]).max()) if idx<len(r['E']) else float('nan')
    ch=chat_after(r,ts,off=0.1,win=0.1)
    res_main[lw]=dict(ts=ts*1e3,te=te,emax_after=emax,chat=ch,sig_end=float(abs(r['sig'][-1])),
                      sig_tailmax=float(abs(r['sig'][int(len(r['sig'])*0.5):]).max()))
    print(lw,res_main[lw],flush=True)
out['main']=res_main
# different offsets for complex STA vs others: settling of sigma
off={}
for d0_ in [0.05,0.1,0.2,0.4]:
    pp=P['R']-d0_+0j; row={}
    for lw in ['cSTA','cFO','rSTAn','rSTAc']:
        r=sim_robot(lw,40,24,P,pp,0j,6.0); row[lw]=settle_sig(r)*1e3
    off[d0_]=row; print(d0_,row,flush=True)
out['offsets']=off
# disturbance
dd=lambda t:0.5*(math.sin(4*t)+1j*math.cos(3*t))
dist={}
for lw in ['cSTA','cFO','rSTAn','rSTAc','mSTA']:
    r=sim_robot(lw,40,24,P,p0,0j,T,dist=dd)
    ts=settle_sig(r); idx=int(ts/(r['dt']*r['stride']))+1
    dist[lw]=dict(ts=ts*1e3,sig_tailmax=float(abs(r['sig'][int(len(r['sig'])*0.5):]).max()),
        emax_after=float(abs(r['E'][idx:]).max()) if idx<len(r['E']) else None,chat=chat_after(r,ts))
    print('dist',lw,dist[lw],flush=True)
out['dist']=dist
# phase misalignment: other theta
mis={}
for th in [0.0,0.7,1.2,1.5]:
    Pm=dict(P); Pm['th']=th
    row={}
    for lw in ['cSTA','mSTA']:
        r=sim_robot(lw,40,24,Pm,p0,0j,T)
        row[lw]=dict(ts=settle_sig(r)*1e3,sig_end=float(abs(r['sig'][-1])),sigmax_tail=float(abs(r['sig'][len(r['sig'])//2:]).max()))
    mis[th]=row; print('theta',th,row,flush=True)
out['mis']=mis
json.dump(out,open('rexp2.json','w'),default=float)
