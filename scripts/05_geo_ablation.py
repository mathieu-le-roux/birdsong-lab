"""Post-hoc geographic/seasonal filter ablation on the BirdNET 3.0 base run: scores of classes whose geomodel probability (lat, lon, week) is < THR are set to 0.
Week convention assumed: BirdNET 48-week year (4 weeks per month). Paired cluster bootstrap vs the unfiltered run on the TEST split."""
import sys, json, numpy as np, pandas as pd, birdnet, datetime
sys.path.insert(0,"src"); from birdsonglab.evalkit import *
THR=0.03; tag="bn3_base"; m=load_manifest(); classes=sorted(m["species"].unique()); Y=onehot(m,classes)
te=(m["split"]=="test").values; mt=m[te].reset_index(drop=True); Yt=Y[te]
S,_,_=score_matrix(tag,m,classes); Sx,_,_=score_matrix(tag,m,classes,tmax=9.0)
g=birdnet.load("geo","3.0","onnx"); cache={}; allow=np.ones_like(S,dtype=bool); n_geo=0
for i,r in m.iterrows():
    if pd.isna(r["lat"]) or pd.isna(r["lon"]) or not r["date"]: continue
    d=datetime.date.fromisoformat(r["date"]); wk=(d.month-1)*4+min((d.day-1)//7+1,4); key=(round(float(r["lat"]),1),round(float(r["lon"]),1),wk)
    if key not in cache:
        sp={s.split("_")[0] for s,p in zip(g.predict(key[0],key[1],week=wk,min_confidence=THR).species_list,[0]*0)} if False else set(g.predict(key[0],key[1],week=wk,min_confidence=THR).to_set())
        cache[key]={s.split("_")[0] for s in sp}
    allow[i]=np.array([c in cache[key] for c in classes]); n_geo+=1
Sg=np.where(allow,S,0); Sgx=np.where(allow,Sx,0)
lost=int(((Y==1)&(~allow)&(S>=0.5)).sum()); true_pairs=int((Y==1).sum())
f=lambda S_,Sx_:{"AP_full":cluster_boot(mt,lambda i:macro_ap(Yt[i],S_[te][i]),B=400),"AP_excerpt9s":cluster_boot(mt,lambda i:macro_ap(Yt[i],Sx_[te][i]),B=400)}
res={"files_with_geo":n_geo,"geo_threshold":THR,"true_species_masked_among_confident_detections(all files)":lost,"true_pairs":true_pairs,"unfiltered":f(S,Sx),"geo_filtered":f(Sg,Sgx),
 "delta_AP_full":cluster_boot(mt,lambda i:macro_ap(Yt[i],Sg[te][i])-macro_ap(Yt[i],S[te][i]),B=400),
 "delta_AP_excerpt":cluster_boot(mt,lambda i:macro_ap(Yt[i],Sgx[te][i])-macro_ap(Yt[i],Sx[te][i]),B=400)}
# open-set effect: top-1 over the full BirdNET label space, with and without the geo mask
import glob, os
raw=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"results/raw/{tag}/*.parquet"))]); raw["sci"]=raw["species_name"].str.split("_").str[0]
mx=raw.groupby(["input","sci"])["confidence"].max().reset_index(); byfile={k:g for k,g in mx.groupby("input")}
ok0=[];ok1=[];nset=[]
for i,r in m.iterrows():
    g_=byfile[[k for k in byfile if os.path.basename(k)==os.path.basename(r["file"])][0]]
    d=datetime.date.fromisoformat(r["date"]); wk=(d.month-1)*4+min((d.day-1)//7+1,4); key=(round(float(r["lat"]),1),round(float(r["lon"]),1),wk)
    a=g_.loc[g_["confidence"].idxmax(),"sci"]; gg=g_[g_["sci"].isin(cache[key])]
    b=gg.loc[gg["confidence"].idxmax(),"sci"] if len(gg) else None
    ok0.append(a==r["species"]); ok1.append(b==r["species"]); nset.append(len(cache[key]))
ok0=np.array(ok0);ok1=np.array(ok1)
res["open_set_top1"]={"unfiltered_all_files":float(ok0.mean()),"geo_filtered_all_files":float(ok1.mean()),"unfiltered_test":float(ok0[te].mean()),"geo_filtered_test":float(ok1[te].mean()),
  "mean_species_allowed_per_site_week":float(np.mean(nset)),"McNemar_all_files(unfiltered_only,filtered_only,p)":mcnemar_exact(ok0.astype(int),ok1.astype(int))}
json.dump(res,open("results/geo_ablation.json","w"),indent=1,default=float); print(json.dumps(res,indent=1,default=float))
