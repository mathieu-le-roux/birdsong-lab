"""Fetch (a) Silero VAD ONNX weights (MIT) and (b) three LibriVox recordings (public domain mark per archive.org metadata), 4 min each, for the speech segments."""
import json, urllib.request, subprocess, pathlib, csv
pathlib.Path("data/speech").mkdir(parents=True,exist_ok=True)
subprocess.run(["curl","-s","-L","-o","data/silero_vad.onnx","https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"],check=True)
q="https://archive.org/advancedsearch.php?q=collection%3Alibrivoxaudio+AND+mediatype%3Aaudio+AND+language%3Aeng&fl%5B%5D=identifier&rows=60&output=json&sort%5B%5D=downloads+desc"
ids=[d["identifier"] for d in json.load(urllib.request.urlopen(q,timeout=30))["response"]["docs"]]
rows=[]
for i in ids:
    if len(rows)>=3: break
    md=json.load(urllib.request.urlopen(f"https://archive.org/metadata/{i}",timeout=30)); m=md["metadata"]
    if "publicdomain" not in str(m.get("licenseurl","")): continue
    fs=[f for f in md["files"] if f["name"].endswith("64kb.mp3") and 3e6<int(f.get("size",0))<2.5e7]
    if not fs: continue
    u=f"https://archive.org/download/{i}/{fs[0]['name']}"; out=f"data/speech/{i}.mp3"
    if subprocess.run(["curl","-s","-L","-m","80","-o",out,u]).returncode: continue
    subprocess.run(["ffmpeg","-v","error","-y","-i",out,"-t","240","-ac","1","-ar","16000",f"data/speech/{i}.wav"],check=True)
    rows.append(dict(id=i,title=m.get("title"),creator=m.get("creator"),licence=m.get("licenseurl"),url=u))
    print(rows[-1])
with open("data/speech_manifest.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=["id","title","creator","licence","url"]); w.writeheader(); w.writerows(rows)
