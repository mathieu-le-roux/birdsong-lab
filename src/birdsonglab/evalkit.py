"""Evaluation utilities: file-level one-vs-rest scoring, author-clustered bootstrap, calibration, agreement."""
import glob, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.isotonic import IsotonicRegression
SEED=20261208
def load_manifest():
    m=pd.read_csv("data/manifest.csv"); m["file"]=m["file"].astype(str); return m
def score_matrix(tag, manifest, classes, tmax=None):
    """File-level score = max over windows of the class confidence (0 if below 0.01 logging floor).
    Returns S (n_files x n_classes), plus top-1 over the FULL label space (open set)."""
    df=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"results/raw/{tag}/*.parquet"))])
    if tmax is not None: df=df[df["end_time"]<=tmax+1e-6]
    df["sci"]=df["species_name"].str.split("_").str[0]
    mx=df.groupby(["input","sci"])["confidence"].max().reset_index()
    import os; idx={os.path.basename(f):i for i,f in enumerate(manifest["file"])}
    S=np.zeros((len(manifest),len(classes))); cidx={c:j for j,c in enumerate(classes)}
    open_top=[None]*len(manifest); open_top_s=np.zeros(len(manifest))
    for inp,g in mx.groupby("input"):
        i=idx[os.path.basename(inp)]; b=g.loc[g["confidence"].idxmax()]; open_top[i]=b["sci"]; open_top_s[i]=b["confidence"]
        for sci,c in zip(g["sci"],g["confidence"]):
            if sci in cidx: S[i,cidx[sci]]=c
    return S, open_top, open_top_s
def onehot(manifest, classes):
    return np.array([[1 if s==c else 0 for c in classes] for s in manifest["species"]])
def macro_ap(Y,S):
    return float(np.mean([average_precision_score(Y[:,j],S[:,j]) for j in range(Y.shape[1]) if Y[:,j].sum()>0]))
def cluster_boot(manifest, fn, B=2000, seed=SEED):
    """Resample authors (clusters) with replacement; fn(idx_array)->float. Returns point, lo, hi (95% percentile CI)."""
    rng=np.random.default_rng(seed); groups=[np.where(manifest["author"].values==a)[0] for a in sorted(manifest["author"].unique())]
    vals=[]
    for _ in range(B):
        pick=rng.integers(0,len(groups),len(groups)); idx=np.concatenate([groups[k] for k in pick])
        try: vals.append(fn(idx))
        except Exception: pass
    return float(fn(np.arange(len(manifest)))), float(np.percentile(vals,2.5)), float(np.percentile(vals,97.5))
def pick_threshold(Y,S):
    """Threshold maximising micro-F1 on the given (dev) pairs."""
    ths=np.unique(np.round(S.ravel(),3)); best=(0,0.5)
    for t in ths:
        P=S>=t; tp=(P&(Y==1)).sum(); fp=(P&(Y==0)).sum(); fn=((~P)&(Y==1)).sum()
        f=2*tp/max(2*tp+fp+fn,1)
        if f>best[0]: best=(f,float(t))
    return best[1]
def prf(Y,S,t):
    P=S>=t; tp=(P&(Y==1)).sum(); fp=(P&(Y==0)).sum(); fn=((~P)&(Y==1)).sum()
    p=tp/max(tp+fp,1); r=tp/max(tp+fn,1); return p,r,2*p*r/max(p+r,1e-9)
def ece(y,p,bins=10):
    edges=np.linspace(0,1,bins+1); tot=0; rows=[]
    for a,b in zip(edges[:-1],edges[1:]):
        m=(p>=a)&((p<b)|((b==1)&(p<=b)))
        if m.sum(): tot+=m.sum()*abs(y[m].mean()-p[m].mean()); rows.append((a,b,int(m.sum()),float(p[m].mean()),float(y[m].mean())))
    return tot/len(y), rows
def brier(y,p): return float(np.mean((p-y)**2))
def isotonic_fit(y,p): return IsotonicRegression(out_of_bounds="clip",y_min=0,y_max=1).fit(p,y)
def cohen_kappa(a,b):
    a=np.asarray(a).astype(int); b=np.asarray(b).astype(int); po=(a==b).mean()
    pe=a.mean()*b.mean()+(1-a.mean())*(1-b.mean()); return float((po-pe)/(1-pe)) if pe<1 else float("nan")
def mcnemar_exact(c1,c2):
    """Exact two-sided McNemar on paired correctness vectors."""
    from scipy.stats import binomtest
    b=int(((c1==1)&(c2==0)).sum()); c=int(((c1==0)&(c2==1)).sum())
    return b,c,(1.0 if b+c==0 else float(binomtest(b,b+c,0.5).pvalue))
