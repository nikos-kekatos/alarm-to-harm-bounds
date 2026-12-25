"""Trace of |f1| after a one-sample 0.2 pu load pulse on the GRC plant.
Shows that the post-pulse deviation is an oscillation (sign changes of f1) whose envelope grows over tens of seconds.
Output: results/r3_grc_pulse_trace.json"""
import sys; sys.path.insert(0,'.')
import numpy as np, grc, r2_grc_committed as r2
from r2_grc_committed import P, DT, DT_SIM
Kp,Tp,Tt,Tg,R,B_,T,Ki=(P[k] for k in ("Kp","Tp","Tt","Tg","R","B","T","Ki"))
g=grc.G_GRC
for A in (0.2,):
  x=np.zeros(9); f=[]
  for s in range(int(90/DT_SIM)):
    ak=A if s*DT_SIM<DT else 0
    f1,Pm1,Pv1,f2,Pm2,Pv2,Pt,z1,z2=x
    df1=(Kp/Tp)*(Pm1-ak-Pt)-f1/Tp; df2=(Kp/Tp)*(Pm2+Pt)-f2/Tp
    dPm1=np.clip((Pv1-Pm1)/Tt,-g,g); dPm2=np.clip((Pv2-Pm2)/Tt,-g,g)
    dPv1=(-Ki*z1-f1/R-Pv1)/Tg; dPv2=(-Ki*z2-f2/R-Pv2)/Tg
    x=x+DT_SIM*np.array([df1,dPm1,dPv1,df2,dPm2,dPv2,T*(f1-f2),B_*f1+Pt,B_*f2-Pt])
    if s%1000==0: f.append(f1)
  f=np.array(f); sc=np.nonzero(np.diff(np.sign(f)))[0]
  import json; json.dump(dict(script="code/r3_grc_pulse_trace.py",date="2026-11-15",amplitude_pu=A,f1_sign_changes_after_s=[int(v) for v in sc],max_abs_f1_per_10s={str(t0):round(float(np.abs(f[t0:t0+10]).max()),3) for t0 in range(0,90,10)}),open("../results/r3_grc_pulse_trace.json","w"),indent=1)
