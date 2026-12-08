"""Compare runs. Controls for clip length: (a) full file, (b) fixed-duration EXCERPT (windows ending within the first 9 s; every file is >= 2 s, 9 s is the shortest-common
cut that keeps most files intact), (c) stratified by file duration. Paired tests vs the reference run on the TEST split.
usage: 04_compare.py REF TAG [TAG ...]"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0,"src"); from birdsonglab.evalkit import *
ref,tags=sys.argv[1],sys.argv[1:]; m=load_manifest(); classes=sorted(m["species"].unique()); Y=onehot(m,classes)
dev=(m["split"]=="dev").values; te=~dev; mt=m[te].reset_index(drop=True); Yt=Y[te]; TM=9.0
dur=mt["duration_s"].values; strata={"<10s":dur<10,"10-30s":(dur>=10)&(dur<30),">=30s":dur>=30}
def top1(S): return np.array(classes)[S.argmax(1)]==mt["species"].values
out={}; cache={}; full={}
for t in tags:
    S,_,_=score_matrix(t,m,classes); Sx,_,_=score_matrix(t,m,classes,tmax=TM); cache[t]=(S[te],Sx[te]); full[t]=S
    e,_=ece(Yt.ravel(),S[te].ravel())
    r={"AP_full":cluster_boot(mt,lambda i:macro_ap(Yt[i],S[te][i]),B=400),"AP_excerpt9s":cluster_boot(mt,lambda i:macro_ap(Yt[i],Sx[te][i]),B=400),
       "top1_closed_full":float(top1(S[te]).mean()),"top1_closed_excerpt":float(top1(Sx[te]).mean()),"ECE_full":e,
       "AP_by_duration":{k:(macro_ap(Yt[v],S[te][v]) if v.sum()>5 else None) for k,v in strata.items()},"n_by_duration":{k:int(v.sum()) for k,v in strata.items()}}
    out[t]=r
Sr,Sxr=cache[ref]; cmp={}
for t in tags:
    if t==ref: continue
    St,Sxt=cache[t]
    d_full=cluster_boot(mt,lambda i:macro_ap(Yt[i],St[i])-macro_ap(Yt[i],Sr[i]),B=400)
    d_exc=cluster_boot(mt,lambda i:macro_ap(Yt[i],Sxt[i])-macro_ap(Yt[i],Sxr[i]),B=400)
    b,c,p=mcnemar_exact(top1(Sr).astype(int),top1(St).astype(int))
    th_r=pick_threshold(Y[dev],full[ref][dev]); th_t=pick_threshold(Y[dev],full[t][dev])
    k=cohen_kappa((Sr>=th_r).ravel(),(St>=th_t).ravel())
    cmp[t]={"delta_AP_full(t-ref)":d_full,"delta_AP_excerpt9s(t-ref)":d_exc,"McNemar_top1_closed":{"ref_only_correct":b,"other_only_correct":c,"p_exact":p},"kappa_vs_ref_at_dev_thresholds":k,"thresholds":[th_r,th_t]}
json.dump({"reference":ref,"runs":out,"paired_vs_ref":cmp},open("results/comparison.json","w"),indent=1,default=float)
print(json.dumps({"runs":{t:{k:(v if not isinstance(v,list) else [round(x,3) for x in v]) for k,v in r.items() if k in("AP_full","AP_excerpt9s","top1_closed_full","top1_closed_excerpt","ECE_full","AP_by_duration")} for t,r in out.items()},"paired":cmp},indent=1,default=float))
