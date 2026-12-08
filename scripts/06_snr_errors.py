"""SNR-stratified accuracy. SNR proxy = 90th minus 20th percentile of frame energy (dB) in the 1-10 kHz band: a crude 'signal above noise floor' dynamic range, NOT a calibrated SNR.
Uses all 225 files (no fitting involved); tertiles of the proxy; BirdNET 3.0 base, closed-set top-1."""
import sys, json, numpy as np, pandas as pd, scipy.io.wavfile as wf, scipy.signal as sg
sys.path.insert(0,"src"); from birdsonglab.evalkit import *
m=load_manifest(); classes=sorted(m["species"].unique()); S,_,_=score_matrix("bn3_base",m,classes); ok=(np.array(classes)[S.argmax(1)]==m["species"].values)
prox=[]
for f in m["file"]:
    sr,x=wf.read(f); x=x.astype(np.float32)/32768; b=sg.butter(4,[1000,10000],"bandpass",fs=sr,output="sos"); y=sg.sosfilt(b,x)
    w=int(0.025*sr); h=int(0.010*sr); e=np.array([np.mean(y[i:i+w]**2) for i in range(0,max(len(y)-w,1),h)])+1e-12; e=10*np.log10(e); prox.append(np.percentile(e,90)-np.percentile(e,20))
m["snr_proxy_db"]=prox; q=np.quantile(prox,[1/3,2/3]); m["snr_bin"]=np.where(m["snr_proxy_db"]<q[0],"low",np.where(m["snr_proxy_db"]<q[1],"mid","high")); m["ok"]=ok
from scipy.stats import beta
out={}
for b,g in m.groupby("snr_bin"):
    k,n=int(g["ok"].sum()),len(g); lo=beta.ppf(0.025,k,n-k+1) if k else 0; hi=beta.ppf(0.975,k+1,n-k) if k<n else 1
    out[b]={"n":n,"top1_closed":k/n,"wilson_like_95CI(Clopper-Pearson)":[float(lo),float(hi)],"proxy_range_dB":[float(g["snr_proxy_db"].min()),float(g["snr_proxy_db"].max())]}
json.dump(out,open("results/snr_errors.json","w"),indent=1); print(json.dumps(out,indent=1))
