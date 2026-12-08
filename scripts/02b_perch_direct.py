"""Perch 2.0 inference in ONE process on the SavedModel shipped with the birdnet package (the library's multi-process pipeline runs out of memory on a 2 GB machine).
5 s windows at 32 kHz, no overlap, batch of 1 window; score = sigmoid(logit) (monotone, so AP/ranking is unaffected, but the value is NOT a calibrated probability).
usage: 02b_perch_direct.py TAG [--overlap S] [--budget SEC]. Resumable in chunks of 1 file."""
import os, sys, time, argparse, pathlib, numpy as np, pandas as pd, scipy.io.wavfile as wf, scipy.signal as sg
os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--overlap",type=float,default=0.0); ap.add_argument("--budget",type=float,default=95); ap.add_argument("--split",default=None); a=ap.parse_args(); t0=time.time()
    import tensorflow as tf
    P=os.path.expanduser("~/.local/share/birdnet/acoustic-models/perch-v2/perch-v2-cpu"); mdl=tf.saved_model.load(P); f=mdl.signatures["serving_default"]
    labels=pd.read_csv(P+"/assets/labels.csv")["inat2024_fsd50k"].astype(str).tolist(); SR,W=32000,160000; hop=int((5.0-a.overlap)*SR)
    mf=pd.read_csv("data/manifest.csv"); files=mf["file"].tolist(); keep=set(mf.index[mf["split"]==a.split]) if a.split else set(range(len(files))); out=pathlib.Path("results/raw")/a.tag; out.mkdir(parents=True,exist_ok=True); done=True
    for i in range(0,len(files),1):
        if i not in keep: continue
        o=out/f"f{i:04d}.parquet"
        if o.exists(): continue
        if time.time()-t0>a.budget: done=False; break
        rows=[]
        for fn in files[i:i+1]:
            sr,x=wf.read(fn); x=x.astype(np.float32)/32768; x=sg.resample_poly(x,SR,sr) if sr!=SR else x
            starts=list(range(0,max(len(x)-W,0)+1,hop)) or [0]
            if starts[-1]+W<len(x) and a.overlap==0: starts.append(starts[-1]+hop)
            chunks=[np.pad(x[s:s+W],(0,max(0,W-len(x[s:s+W])))) for s in starts]
            for j in range(0,len(chunks),1):
                lg=f(inputs=tf.constant(np.stack(chunks[j:j+1])))["label"].numpy(); p=1/(1+np.exp(-lg))
                for k in range(p.shape[0]):
                    s=starts[j+k]/SR; idx=np.argsort(-p[k])[:15]
                    for q in idx:
                        if p[k,q]>=0.01: rows.append((os.path.abspath(fn),s,min(s+5.0,len(x)/SR),labels[q],float(p[k,q])))
        pd.DataFrame(rows,columns=["input","start_time","end_time","species_name","confidence"]).to_parquet(o); print("batch",i,round(time.time()-t0),flush=True)
    print("COMPLETE" if done else "PARTIAL",a.tag)
if __name__=="__main__": main()
