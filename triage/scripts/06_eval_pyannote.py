"""Triage evaluation with pyannote voice detector (see 05_pyannote_vad.py). Identical protocol to 04_triage_eval.py. Unit = 1-minute slot. Score = max BirdNET 3.0 confidence over the three focal species in that minute's 3 s windows (optionally after masking windows that contain human voice).
Policy = send the top-k% highest-scoring minutes to a human listener. Operating threshold chosen on DEV streams (lowest score threshold reaching DEV recall >= 0.90), applied unchanged to TEST streams.
Uncertainty: bootstrap over 10-minute blocks (blocks are the independent resampling unit; a minute's neighbours share noise conditions). 2000 resamples, fixed seed."""
import json, sys, numpy as np, pandas as pd, pathlib
sys.path.insert(0,"src"); from birdsonglab.evalkit import ece, brier, isotonic_fit
FOCAL=["Turdus philomelos","Sylvia atricapilla","Phylloscopus collybita"]; SEED=20261209; rng=np.random.default_rng(SEED)
T=json.load(open("triage/data/truth.json")); tm=pd.DataFrame(T); N=len(tm); R=pathlib.Path("triage/results"); 
def win_table(s):
    d=pd.read_parquet(R/f"raw/stream{s}.parquet"); d["sci"]=d["species_name"].str.split("_").str[0]; d["minute"]=(d["start_time"]//60).astype(int); d["w"]=(d["start_time"]//3).astype(int); return d
vad={s:np.load(R/f"raw/vadpy_stream{s}.npy").astype(np.float32) for s in range(10)}  # pyannote segmentation-3.0
def win_speech(s):  # speech fraction per 3 s window (precomputed by 05_pyannote_vad.py, ~17 ms frames, p>0.5)
    return vad[s]
# per-window focal score (max over focal classes) for each stream
W={}
for s in range(10):
    d=win_table(s); nw=1800//3; sc=np.zeros(nw); g=d[d["sci"].isin(FOCAL)].groupby("w")["confidence"].max()
    sc[g.index.values.clip(0,nw-1)]=g.values; W[s]=(sc,win_speech(s)[:nw])
def minute_scores(mask_thr=None):
    out=[]
    for s in range(10):
        sc,sp=W[s]; sc=sc.copy()
        if mask_thr is not None: sc[sp>=mask_thr]=0.0
        out.append(sc.reshape(30,20).max(1))
    return np.concatenate(out)
y=tm["has_focal"].values.astype(int); stream=tm["stream"].values; split=tm["split"].values; block=(stream*3+tm["minute"].values//10)
spf=np.concatenate([W[s][1].reshape(30,20).mean(1) for s in range(10)])   # VAD speech fraction per minute
def curve(score,idx,jit=50):
    """Expected recall vs fraction listened, ties broken at random (averaged over `jit` draws). Returns fractions k/n and recall."""
    sc,yy=score[idx],y[idx]; n=len(idx); rec=np.zeros(n+1)
    for _ in range(jit):
        o=np.lexsort((rng.random(n),-sc)); rec[1:]+=np.cumsum(yy[o])/max(yy.sum(),1)
    return np.arange(n+1)/n, rec/jit
def auc(f,r): return float(np.trapezoid(r,f))
def oracle_auc(idx): p=y[idx].mean(); return 1-p/2
def listen_for(f,r,target): i=np.searchsorted(r,target-1e-9); return float(f[min(i,len(f)-1)])
def rec_at(f,r,k): return float(np.interp(k,f,r))
def boot_blocks(idx,fn,B=2000):
    bl=np.unique(block[idx]); G=[idx[block[idx]==b] for b in bl]; vals=[]
    for _ in range(B):
        pick=rng.integers(0,len(G),len(G)); vals.append(fn(np.concatenate([G[k] for k in pick])))
    return float(np.percentile(vals,2.5)),float(np.percentile(vals,97.5))
dev=np.where(split=="dev")[0]; te=np.where(split=="test")[0]; res={"n_dev_minutes":len(dev),"n_test_minutes":len(te),"focal_minutes_dev":int(y[dev].sum()),"focal_minutes_test":int(y[te].sum())}
# --- masking choice on DEV (AUC), then everything on TEST
variants={"no_mask":None,"mask_speech>=0.1":0.1,"mask_speech>=0.3":0.3,"mask_speech>=0.5":0.5}; S={k:minute_scores(v) for k,v in variants.items()}
res["dev_AUC_by_variant"]={k:auc(*curve(S[k],dev)) for k in variants}; best=max(res["dev_AUC_by_variant"],key=res["dev_AUC_by_variant"].get); res["mask_variant_selected_on_dev"]=best
def summarise(score,idx,boot=True,B=1000):
    f,r=curve(score,idx,jit=30); o={"AUC":auc(f,r),"AUC_oracle":oracle_auc(idx),"AUC_random":0.5}
    o["triage_gain_(AUC-0.5)/(oracle-0.5)"]=(o["AUC"]-0.5)/(o["AUC_oracle"]-0.5)
    for k in (0.05,0.10,0.20,0.30): o[f"recall@{int(k*100)}%listen"]=rec_at(f,r,k)
    for t in (0.8,0.9,0.95): o[f"listen_for_recall_{int(t*100)}"]=listen_for(f,r,t)
    if boot:
        o["AUC_CI"]=boot_blocks(idx,lambda i:auc(*curve(score,i,jit=5)),B=B)
        for k in (0.10,0.20): o[f"recall@{int(k*100)}%_CI"]=boot_blocks(idx,lambda i,k=k:float(np.interp(k,*curve(score,i,jit=5))),B=B)
    return o
res["test_by_variant"]={k:summarise(S[k],te,boot=(k in("no_mask",best))) for k in variants}
# --- operating point: threshold on DEV reaching recall>=0.9 (selected variant), applied to TEST
sel=S[best]; ths=np.unique(sel[dev])
# use the HIGHEST threshold that still reaches 0.9 dev recall
cand=[t for t in sorted(ths) if (sel[dev][y[dev]==1]>=t).mean()>=0.9]; thr=float(max(cand))
sel_te=sel[te]>=thr; rec=lambda i:float((sel[i][y[i]==1]>=thr).mean()); lis=lambda i:float((sel[i]>=thr).mean())
res["operating_point"]={"threshold_from_dev":thr,"dev_recall":rec(dev),"dev_listen_fraction":lis(dev),"test_recall":rec(te),"test_recall_CI":boot_blocks(te,rec),"test_listen_fraction":lis(te),"test_listen_fraction_CI":boot_blocks(te,lis),
  "test_listening_hours_saved_per_100h":100*(1-lis(te)),"test_missed_focal_minutes":int(((sel[te]<thr)&(y[te]==1)).sum()),"test_focal_minutes":int(y[te].sum())}
# --- calibration of minute score (isotonic on dev)
iso=isotonic_fit(y[dev],sel[dev]); p=iso.predict(sel[te]); e0,_=ece(y[te],sel[te]); e1,rows=ece(y[te],p)
res["calibration_minute_score_test"]={"ECE_raw":e0,"Brier_raw":brier(y[te],sel[te]),"ECE_isotonic_fit_on_dev":e1,"Brier_isotonic":brier(y[te],p)}
# --- privacy / voice detection quality (VAD vs truth, minute level, speech>=? truth speech minutes)
vs=(spf>0.05); ts=tm["has_speech"].values
res["vad_minute_detection_test"]={"precision":float((ts[te]&vs[te]).sum()/max(vs[te].sum(),1)),"recall":float((ts[te]&vs[te]).sum()/max(ts[te].sum(),1)),"n_true_speech_minutes":int(ts[te].sum())}
sel_idx=te[sel_te]; res["privacy_at_operating_point"]={"speech_minutes_forwarded_to_listener":int(ts[sel_idx].sum()),"of_true_speech_minutes":int(ts[te].sum()),
  "recall_if_minutes_with_vad_speech>5%_are_never_forwarded":float(((sel[te]>=thr)&(~vs[te])&(y[te]==1)).sum()/y[te].sum()),"listen_fraction_in_that_case":float(((sel[te]>=thr)&(~vs[te])).mean())}
# --- error taxonomy (test, operating point)
def kinds(i): return {e["kind"] for e in T[i]["events"]}
miss=[i for i in te if y[i]==1 and sel[i]<thr]; fa=[i for i in te if y[i]==0 and sel[i]>=thr]
def overlap(i):
    ev=T[i]["events"]; f=[e for e in ev if e["kind"]=="focal"][0]; return sorted({e["kind"] for e in ev if e["kind"]!="focal" and e["start"]<f["end"] and e["end"]>f["start"]})
tax_m={"overlapped_by_speech":0,"overlapped_by_vehicle/wind/rain":0,"overlapped_by_other_bird":0,"no_overlap_(quiet/low_level)":0}
for i in miss:
    o=overlap(i); 
    if "speech" in o: tax_m["overlapped_by_speech"]+=1
    elif set(o)&{"vehicle","wind","rain"}: tax_m["overlapped_by_vehicle/wind/rain"]+=1
    elif "bird_nontarget" in o: tax_m["overlapped_by_other_bird"]+=1
    else: tax_m["no_overlap_(quiet/low_level)"]+=1
tax_f={"contains_nontarget_bird":0,"contains_speech":0,"contains_vehicle/wind/rain":0,"empty_background_only":0}
for i in fa:
    k=kinds(i)
    if "bird_nontarget" in k: tax_f["contains_nontarget_bird"]+=1
    elif "speech" in k: tax_f["contains_speech"]+=1
    elif k&{"vehicle","wind","rain"}: tax_f["contains_vehicle/wind/rain"]+=1
    else: tax_f["empty_background_only"]+=1
res["error_taxonomy_test"]={"missed_focal_minutes":tax_m,"false_alarm_minutes":tax_f,"n_false_alarms":len(fa)}
# false-alarm species: which non-focal bird triggers focal detections
fa_sp={}
for i in fa:
    for e in T[i]["events"]:
        if e["kind"]=="bird_nontarget": fa_sp[e["species"]]=fa_sp.get(e["species"],0)+1
res["false_alarm_minutes_by_nontarget_species_present"]=fa_sp
json.dump(res,open("triage/results/triage_metrics_pyannote.json","w"),indent=1,default=float); np.save("triage/results/minute_scores_pyannote.npy",np.vstack([S[k] for k in variants]))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(6.2,4.6))
for k,c in (("no_mask","C0"),(best,"C1")):
    if k==best and best=="no_mask": continue
    f,r=curve(S[k],te,jit=50); ax.plot(f*100,r,c,label=f"BirdNET 3.0 + pyannote VAD, {k}")
f0=np.linspace(0,1,101); ax.plot(f0*100,f0,"k--",label="random / uniform sampling"); po=np.sort(y[te])[::-1]; ax.plot(np.arange(len(te)+1)/len(te)*100,np.minimum(1,np.arange(len(te)+1)/y[te].sum()),"g:",label="oracle")
ax.plot(res["operating_point"]["test_listen_fraction"]*100,res["operating_point"]["test_recall"],"r*",ms=12,label="operating point (set on dev)")
ax.set_xlabel("% of minutes sent to a human listener"); ax.set_ylabel("recall of focal-species minutes"); ax.set_title("Triage curve, TEST streams (synthetic)"); ax.legend(fontsize=8); ax.grid(alpha=.3); plt.tight_layout(); plt.savefig("triage/results/fig_triage_curve_pyannote.png",dpi=140)
print(json.dumps(res,indent=1,default=float))
