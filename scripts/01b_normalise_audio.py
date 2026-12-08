"""Decode every downloaded file to 48 kHz mono 16-bit WAV (models resample internally; this only removes container differences)."""
import pandas as pd, subprocess, pathlib
m=pd.read_csv("data/manifest.csv"); pathlib.Path("data/wav").mkdir(exist_ok=True); new=[]
for f in m["file"]:
    o="data/wav/"+pathlib.Path(f).stem+".wav"
    if not pathlib.Path(o).exists(): subprocess.run(["ffmpeg","-v","error","-y","-i",f,"-ac","1","-ar","48000","-sample_fmt","s16",o],check=True)
    new.append(o)
m["file"]=new; m.to_csv("data/manifest.csv",index=False); print(len(new))
