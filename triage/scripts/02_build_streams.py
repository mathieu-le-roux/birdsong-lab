"""Build synthetic passive-acoustic-style streams with exact per-minute ground truth.
10 streams x 30 min, 48 kHz mono. Streams 0-4 = DEV (use only dev-split bird clips), streams 5-9 = TEST (only test-split clips; observers never overlap).
Per minute (independent draws): focal-species event 15%, non-target bird 30%, speech 12% (LibriVox, public domain), vehicle pass-by 8% (synthetic), wind 6% (synthetic), rain 4% (synthetic).
Focal species (the monitoring targets): Song Thrush, Eurasian Blackcap, Common Chiffchaff. Bird clip level is drawn so the clip sits between ~3 dB below and ~25 dB above the background noise floor,
so some events are barely audible. Everything is seeded."""
import numpy as np, pandas as pd, wave, json, pathlib, scipy.io.wavfile as wf, scipy.signal as sg
SEED=20261209; SR=48000; NS=10; MIN_PER=30
FOCAL={"Turdus philomelos","Sylvia atricapilla","Phylloscopus collybita"}
rng=np.random.default_rng(SEED); M=pd.read_csv("data/manifest.csv")
def load(f,maxs=12.0):
    sr,x=wf.read(f); x=x.astype(np.float32)/32768; return x[:int(maxs*SR)] if sr==SR else None
clips={sp:{s:[] for s in("dev","test")} for sp in M["species"].unique()}
for _,r in M.iterrows():
    x=load(r["file"]); 
    if x is not None and len(x)>SR: clips[r["species"]][r["split"]].append((r["gbif_key"],x))
speech=[]
for f in sorted(pathlib.Path("triage/data/speech").glob("*.wav")):
    sr,x=wf.read(f); speech.append(sg.resample_poly(x.astype(np.float32)/32768,3,1))
rms_db=lambda x:20*np.log10(np.sqrt(np.mean(x**2))+1e-9)
def scale_to(x,db): return x*10**((db-rms_db(x))/20)
def pink(n):
    w=rng.standard_normal(n).astype(np.float32); X=np.fft.rfft(w); f=np.arange(len(X)); f[0]=1; X/=np.sqrt(f); y=np.fft.irfft(X,n).astype(np.float32); return y/np.std(y)
def lp(x,fc,order=4): return sg.sosfilt(sg.butter(order,fc,"low",fs=SR,output="sos"),x).astype(np.float32)
def hp(x,fc,order=4): return sg.sosfilt(sg.butter(order,fc,"high",fs=SR,output="sos"),x).astype(np.float32)
def vehicle(n):
    t=np.arange(n)/SR; f0=np.linspace(rng.uniform(70,95),rng.uniform(100,130),n); ph=2*np.pi*np.cumsum(f0)/SR
    y=sum(np.sin(h*ph)/h for h in range(1,13)).astype(np.float32); y+=0.5*lp(rng.standard_normal(n).astype(np.float32),2000); return y*np.hanning(n).astype(np.float32)
def place(buf,seg,off): seg=seg[:len(buf)-off]; buf[off:off+len(seg)]+=seg; return off,off+len(seg)
pathlib.Path("triage/data/streams").mkdir(parents=True,exist_ok=True); truth=[]; used={}
for s in range(NS):
    split="dev" if s<NS//2 else "test"; path=f"triage/data/streams/stream{s}.wav"
    w=wave.open(path,"wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    drift=0.0
    for mi in range(MIN_PER):
        n=60*SR; drift=0.9*drift+rng.normal(0,0.8); floor=-55+np.clip(drift,-4,4)
        buf=scale_to(pink(n),floor); ev=[]
        def draw(pool_species,k=1):
            sp=pool_species[rng.integers(len(pool_species))]; pool=clips[sp][split]; kk,x=pool[rng.integers(len(pool))]; used[kk]=used.get(kk,0)+1; return sp,kk,x
        if rng.random()<0.15:
            sp,kk,x=draw(sorted(FOCAL)); x=scale_to(x,floor+rng.uniform(3,25)); off=int(rng.integers(0,n-len(x))); a,b=place(buf,x,off); ev.append(dict(kind="focal",species=sp,clip=int(kk),start=a/SR,end=b/SR))
        if rng.random()<0.30:
            for _ in range(int(rng.integers(1,3))):
                sp,kk,x=draw(sorted(set(M.species)-FOCAL)); x=scale_to(x,floor+rng.uniform(3,25)); off=int(rng.integers(0,n-len(x))); a,b=place(buf,x,off); ev.append(dict(kind="bird_nontarget",species=sp,clip=int(kk),start=a/SR,end=b/SR))
        if rng.random()<0.12:
            sp_=speech[rng.integers(len(speech))]; L=int(rng.uniform(10,40)*SR); o=int(rng.integers(0,len(sp_)-L)); x=scale_to(sp_[o:o+L],rng.uniform(-40,-22)); a,b=place(buf,x,int(rng.integers(0,n-L))); ev.append(dict(kind="speech",start=a/SR,end=b/SR))
        if rng.random()<0.08:
            L=int(rng.uniform(15,30)*SR); x=scale_to(vehicle(L),rng.uniform(-45,-28)); a,b=place(buf,x,int(rng.integers(0,n-L))); ev.append(dict(kind="vehicle",start=a/SR,end=b/SR))
        if rng.random()<0.06:
            L=int(rng.uniform(20,50)*SR); x=lp(rng.standard_normal(L).astype(np.float32),500)*(1+0.5*np.sin(np.linspace(0,rng.uniform(2,8),L))).astype(np.float32); x=scale_to(x,rng.uniform(-40,-24)); a,b=place(buf,x,int(rng.integers(0,n-L))); ev.append(dict(kind="wind",start=a/SR,end=b/SR))
        if rng.random()<0.04:
            L=int(rng.uniform(30,60)*SR); x=scale_to(hp(rng.standard_normal(L).astype(np.float32),1000),rng.uniform(-52,-40)); a,b=place(buf,x,int(rng.integers(0,n-L))); ev.append(dict(kind="rain",start=a/SR,end=b/SR))
        peak=np.max(np.abs(buf)); buf=buf/peak*0.9 if peak>0.95 else buf  # avoid clipping
        w.writeframes((np.clip(buf,-1,1)*32767).astype(np.int16).tobytes())
        truth.append(dict(stream=s,split=split,minute=mi,floor_db=float(floor),events=ev,has_focal=any(e["kind"]=="focal" for e in ev),has_speech=any(e["kind"]=="speech" for e in ev)))
    w.close(); print("stream",s,split,flush=True)
json.dump(truth,open("triage/data/truth.json","w"),indent=1)
t=pd.DataFrame(truth); print(t.groupby("split")[["has_focal","has_speech"]].agg(["sum","count"]))
