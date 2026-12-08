"""Run BirdNET 3.0 (3 s windows, no overlap) and Silero VAD over each stream. Resumable per stream: triage/results/raw/streamN.parquet, vad_streamN.npy."""
import sys, time, pathlib, numpy as np, pandas as pd, scipy.io.wavfile as wf, scipy.signal as sg
def main():
    t0=time.time(); budget=float(sys.argv[1]) if len(sys.argv)>1 else 90
    import birdnet; sys.path.insert(0,"src"); from birdsonglab.vad import SileroVAD
    out=pathlib.Path("triage/results/raw"); out.mkdir(parents=True,exist_ok=True); m=None; v=SileroVAD("triage/data/silero_vad.onnx")
    for s in range(10):
        f=out/f"stream{s}.parquet"; g=out/f"vad_stream{s}.npy"; p=f"triage/data/streams/stream{s}.wav"
        if not g.exists():
            sr,x=wf.read(p); x=sg.resample_poly(x.astype(np.float32)/32768,1,3); np.save(g,v.probs(x).astype(np.float16)); del x
        if f.exists(): continue
        if time.time()-t0>budget: print("PARTIAL"); return
        if m is None: m=birdnet.load("acoustic","3.0","onnx")
        r=m.predict(p,top_k=15,default_confidence_threshold=0.01,overlap_duration_s=0.0,n_workers=1,show_stats=None,max_audio_duration_min=40)
        df=pd.DataFrame(r.to_structured_array()); df["input"]=df["input"].astype(str); df.to_parquet(f); print("stream",s,round(time.time()-t0),flush=True)
    print("COMPLETE")
if __name__=="__main__": main()
