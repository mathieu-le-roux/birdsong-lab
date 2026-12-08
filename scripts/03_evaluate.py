"""Evaluate one run (TAG) on the dev/test split. Thresholds and calibrators are fitted on DEV only; all headline numbers are TEST.
usage: 03_evaluate.py TAG   -> results/metrics_TAG.json, results/fig_TAG_*.png"""
import sys, json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0,"src"); from birdsonglab.evalkit import *
from sklearn.metrics import precision_recall_curve
tag=sys.argv[1]; m=load_manifest(); classes=sorted(m["species"].unique())
S,open_top,open_s=score_matrix(tag,m,classes); Y=onehot(m,classes)
dev=(m["split"]=="dev").values; te=~dev; mt=m[te].reset_index(drop=True); Yt,St=Y[te],S[te]
res={"tag":tag,"n_dev_files":int(dev.sum()),"n_test_files":int(te.sum()),"classes":classes}
ap_pt,lo,hi=cluster_boot(mt,lambda i:macro_ap(Yt[i],St[i])); res["test_macro_AP"]=[ap_pt,lo,hi]
res["test_per_class_AP"]={c:float(average_precision_score(Yt[:,j],St[:,j])) for j,c in enumerate(classes)}
th=pick_threshold(Y[dev],S[dev]); res["threshold_from_dev"]=th
res["dev_microF1_at_threshold"]=prf(Y[dev],S[dev],th)[2]
for name,k in (("precision",0),("recall",1),("F1",2)): res["test_"+name]=list(cluster_boot(mt,lambda i,k=k:prf(Yt[i],St[i],th)[k]))
# top-1 accuracy: closed set (9 classes) and open set (any of ~11.7k classes)
ct=np.array([classes[j] for j in St.argmax(1)]); truth=mt["species"].values
res["test_top1_closed"]=list(cluster_boot(mt,lambda i:float((ct[i]==truth[i]).mean())))
op=np.array(open_top,dtype=object)[te]; res["test_top1_open"]=list(cluster_boot(mt,lambda i:float((op[i]==truth[i]).mean())))
# calibration of file-level max score treated as a probability (pairs file x class)
yd,pd_=Y[dev].ravel(),S[dev].ravel(); yt,pt=Yt.ravel(),St.ravel()
e,rows=ece(yt,pt); res["test_ECE_raw"]=e; res["test_Brier_raw"]=brier(yt,pt); res["reliability_raw"]=rows
iso=isotonic_fit(yd,pd_); pc=iso.predict(pt); e2,rows2=ece(yt,pc); res["test_ECE_isotonic_fit_on_dev"]=e2; res["test_Brier_isotonic"]=brier(yt,pc); res["reliability_iso"]=rows2
# error taxonomy (closed-set top-1 errors on test)
genus=lambda s:s.split(" ")[0]; tax={"correct":0,"congener_confusion":0,"other_species_confusion":0,"no_detection_of_truth(<0.01)":0}
for i in range(len(mt)):
    if ct[i]==truth[i]: tax["correct"]+=1
    elif St[i,classes.index(truth[i])]<0.01: tax["no_detection_of_truth(<0.01)"]+=1
    elif genus(ct[i])==genus(truth[i]): tax["congener_confusion"]+=1
    else: tax["other_species_confusion"]+=1
res["test_error_taxonomy_closed_set"]=tax
# open-set false positives: files of species NOT in..., i.e. top-1 over full label space is a non-target species
res["test_open_set_top1_non_target_share"]=float(np.mean([o not in classes for o in op]))
np.save(f"results/S_{tag}.npy",S)
fig,ax=plt.subplots(1,2,figsize=(10,4.2))
ax[0].plot([0,1],[0,1],"k--",lw=1)
for r,lab in ((rows,"raw"),(rows2,"isotonic (fit on dev)")): ax[0].plot([x[3] for x in r],[x[4] for x in r],"o-",label=lab)
ax[0].set_xlabel("mean predicted score"); ax[0].set_ylabel("observed frequency"); ax[0].set_title(f"Reliability, test, ECE raw={e:.3f}"); ax[0].legend()
p,r_,_=precision_recall_curve(yt,pt); ax[1].plot(r_,p); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].set_title("Pooled PR curve, test (file x class pairs)")
plt.tight_layout(); plt.savefig(f"results/fig_{tag}_calib_pr.png",dpi=140)
json.dump(res,open(f"results/metrics_{tag}.json","w"),indent=1,default=float)
print(json.dumps({k:v for k,v in res.items() if not k.startswith("reliability")},indent=1,default=float))
