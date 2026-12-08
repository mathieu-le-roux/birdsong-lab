"""Run an acoustic model over the manifest. Window-level scores for the top-k classes (>= 0.01) are saved per config.
usage: 02_predict.py TAG MODEL [--seg S] [--overlap O] [--fmin HZ]  (MODEL: birdnet3 | perch2)
Resumable: batches of files are cached in results/raw/TAG/."""
import argparse, pathlib, pandas as pd, time, sys, birdnet
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("model"); ap.add_argument("--seg",type=float,default=None)
    ap.add_argument("--overlap",type=float,default=0.0); ap.add_argument("--fmin",type=int,default=0); ap.add_argument("--batch",type=int,default=25)
    ap.add_argument("--budget",type=float,default=95.0,help="stop starting new batches after this many seconds"); a=ap.parse_args()
    t0=time.time()
    files=pd.read_csv("data/manifest.csv")["file"].tolist()
    out=pathlib.Path("results/raw")/a.tag; out.mkdir(parents=True,exist_ok=True)
    if a.model=="birdnet3": m=birdnet.load("acoustic","3.0","onnx"); seg=a.seg or 3.0
    elif a.model=="birdnet24": m=birdnet.load("acoustic","2.4","tf",library="litert"); seg=a.seg or 3.0
    else: m=birdnet.load_perch_v2(); seg=a.seg or 5.0
    kw=dict(top_k=15,default_confidence_threshold=0.01,overlap_duration_s=a.overlap,n_workers=1,show_stats=None)
    if a.fmin: kw["bandpass_fmin"]=a.fmin
    if a.model=="birdnet3": kw["segment_size_s"]=seg
    if a.model=="perch2": kw["apply_sigmoid"]=True
    done=True
    for i in range(0,len(files),a.batch):
        f=out/f"b{i:04d}.parquet"
        if f.exists(): continue
        if time.time()-t0>a.budget: done=False; break
        r=m.predict(files[i:i+a.batch],**kw)
        df=pd.DataFrame(r.to_structured_array()); df["input"]=df["input"].astype(str); df.to_parquet(f)
        print("batch",i,round(time.time()-t0),flush=True)
    print("COMPLETE" if done else "PARTIAL",a.tag)


if __name__=='__main__':
    main()
