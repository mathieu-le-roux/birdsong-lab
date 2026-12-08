"""Perch 2.0 vs BirdNET 3.0 on the TEST split only (Perch was run on test files only, to fit the 1-CPU compute budget; no dev-fitted threshold/calibration for Perch).
Perch scores are sigmoid(logit) and not calibrated. Fixed-duration view: windows ending within the first 10 s (BirdNET 3 s windows: 3 windows to 9 s; Perch 5 s windows: 2 windows)."""
import sys, json, numpy as np
sys.path.insert(0,"src"); from birdsonglab.evalkit import *
from sklearn.metrics import cohen_kappa_score, average_precision_score
m=load_manifest(); classes=sorted(m["species"].unique()); Y=onehot(m,classes); te=(m["split"]=="test").values; mt=m[te].reset_index(drop=True); Yt=Y[te]
res={}; sc={}
for tag in ("bn3_base","perch_base"):
    S,_,_=score_matrix(tag,m,classes); Sx,_,_=score_matrix(tag,m,classes,tmax=10.0); sc[tag]=(S[te],Sx[te])
    top=np.array(classes)[S[te].argmax(1)]==mt["species"].values
    res[tag]={"AP_full":cluster_boot(mt,lambda i:macro_ap(Yt[i],S[te][i]),B=1000),"AP_first10s":cluster_boot(mt,lambda i:macro_ap(Yt[i],Sx[te][i]),B=1000),
      "top1_closed":cluster_boot(mt,lambda i,S=S[te]:float((np.array(classes)[S[i].argmax(1)]==mt["species"].values[i]).mean()),B=1000),
      "per_class_AP":{c:float(average_precision_score(Yt[:,j],S[te][:,j])) for j,c in enumerate(classes)}}
a,b=sc["bn3_base"],sc["perch_base"]
res["perch_minus_bn3"]={"dAP_full":cluster_boot(mt,lambda i:macro_ap(Yt[i],b[0][i])-macro_ap(Yt[i],a[0][i]),B=1000),"dAP_first10s":cluster_boot(mt,lambda i:macro_ap(Yt[i],b[1][i])-macro_ap(Yt[i],a[1][i]),B=1000)}
ca=np.array(classes)[a[0].argmax(1)]==mt["species"].values; cb=np.array(classes)[b[0].argmax(1)]==mt["species"].values
bb,cc,p=mcnemar_exact(ca.astype(int),cb.astype(int)); res["McNemar_top1_closed"]={"bn3_only_correct":bb,"perch_only_correct":cc,"p_exact":p}
res["kappa_top1_class_agreement"]=float(cohen_kappa_score(np.array(classes)[a[0].argmax(1)],np.array(classes)[b[0].argmax(1)]))
json.dump(res,open("results/perch_vs_bn3_test.json","w"),indent=1,default=float)
f=lambda x:"%.3f [%.3f, %.3f]"%tuple(x)
for t in ("bn3_base","perch_base"): print(t,"AP full",f(res[t]["AP_full"]),"first10s",f(res[t]["AP_first10s"]),"top1",f(res[t]["top1_closed"]),{k[:12]:round(v,2) for k,v in res[t]["per_class_AP"].items()})
print("diff",f(res["perch_minus_bn3"]["dAP_full"]),f(res["perch_minus_bn3"]["dAP_first10s"]),res["McNemar_top1_closed"],round(res["kappa_top1_class_agreement"],3))
