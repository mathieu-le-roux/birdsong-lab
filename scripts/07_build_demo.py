"""Build a static, local demo (demo/index.html): spectrogram + window-level BirdNET 3.0 detections + BirdNET 2.4 comparison, human accept/reject (localStorage, JSON export).
Audio is NOT copied: each card links to the source observation. Attribution (author, licence) is shown on every card."""
import sys, json, glob, html, os, numpy as np, pandas as pd, scipy.io.wavfile as wf, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0,"src"); from birdsonglab.evalkit import *
m=load_manifest(); T=m[m["split"]=="test"]; pick=T.groupby("species").head(2).head(14)
def raw(tag): 
    d=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"results/raw/{tag}/*.parquet"))]); d["base"]=d["input"].map(os.path.basename); d["sci"]=d["species_name"].str.split("_").str[0]; return d
a,b=raw("bn3_ov1"),raw("bn24_base"); THR=0.5; cards=[]
for _,r in pick.iterrows():
    base=os.path.basename(r["file"]); sr,x=wf.read(r["file"]); x=x.astype(np.float32)/32768
    fig,ax=plt.subplots(figsize=(9,3)); ax.specgram(x,NFFT=2048,Fs=sr,noverlap=1536,cmap="magma",vmin=-130,vmax=-40); ax.set_ylim(0,12000); ax.set_xlabel("time (s)"); ax.set_ylabel("Hz")
    da=a[(a["base"]==base)&(a["confidence"]>=THR)].sort_values("start_time")
    for k,(_,d) in enumerate(da.iterrows()): ax.axvspan(d["start_time"],d["end_time"],ymin=0.93-0.0*k,ymax=1,color="cyan",alpha=0.5)
    plt.tight_layout(); png=f"spec/{base[:-4]}.png"; plt.savefig("demo/"+png,dpi=90); plt.close()
    def top(df): g=df[df["base"]==base].groupby("species_name")["confidence"].max().sort_values(ascending=False).head(3); return [(k.replace("_"," / "),float(v)) for k,v in g.items()]
    dets=[(f"{d.start_time:.0f}-{d.end_time:.0f}s",d.species_name.replace("_"," / "),float(d.confidence)) for d in da.itertuples()]
    cards.append(dict(id=base[:-4],truth=r["common"],sci=r["species"],author=r["author"],licence=r["licence"],src=r["source"],png=png,v3=top(a),v24=top(b),dets=dets))
rows=[]
for c in cards:
    t3="".join(f"<li>{html.escape(n)}: {s:.2f}</li>" for n,s in c["v3"]); t24="".join(f"<li>{html.escape(n)}: {s:.2f}</li>" for n,s in c["v24"])
    ds="".join(f'<tr data-k="{c["id"]}|{i}"><td>{html.escape(t)}</td><td>{html.escape(n)}</td><td>{s:.2f}</td><td><button onclick="v(this,1)">accept</button> <button onclick="v(this,0)">reject</button></td></tr>' for i,(t,n,s) in enumerate(c["dets"]))
    rows.append(f'<section><h3>{html.escape(c["truth"])} <small>({html.escape(c["sci"])}, community-verified label)</small></h3><img src="{c["png"]}" alt="spectrogram" width="900"><div class="g"><div><b>BirdNET 3.0, top species (max score)</b><ul>{t3}</ul></div><div><b>BirdNET 2.4 (CC BY-NC-SA, comparison only)</b><ul>{t24}</ul></div></div><table><tr><th>window</th><th>species (BirdNET 3.0, score &ge; {THR})</th><th>score</th><th>your review</th></tr>{ds}</table><p class="a">Recording by {html.escape(str(c["author"]))}, {c["licence"]}. Source: <a href="{html.escape(str(c["src"]))}">iNaturalist observation</a>. Spectrogram is a derived image.</p></section>')
page=f"""<!doctype html><meta charset=utf-8><title>Birdsong Lab</title><style>body{{font:15px system-ui;max-width:960px;margin:2em auto;padding:0 1em}}section{{border-top:1px solid #ccc;padding:1em 0}}.g{{display:flex;gap:2em}}td,th{{padding:2px 10px;text-align:left}}.a{{color:#666;font-size:12px}}button.on{{background:#cfc}}</style>
<h1>Birdsong Lab</h1><p>Open-source bird species detection with human review. The model proposes, you decide. Scores are model confidences, not probabilities of presence. Labels come from community-verified observations; background species are not annotated. Test-split recordings only. Methods, numbers and limits: see REPORT.md.</p>
<p><button onclick="ex()">Export my review (JSON)</button></p>{''.join(rows)}
<script>const K='bl_review';let R=JSON.parse(localStorage.getItem(K)||'{{}}');document.querySelectorAll('tr[data-k]').forEach(tr=>{{let s=R[tr.dataset.k];if(s!==undefined)tr.querySelectorAll('button')[s?0:1].classList.add('on')}});
function v(b,x){{let tr=b.closest('tr');R[tr.dataset.k]=x;localStorage.setItem(K,JSON.stringify(R));tr.querySelectorAll('button').forEach(e=>e.classList.remove('on'));b.classList.add('on')}}
function ex(){{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(R,null,1)],{{type:'application/json'}}));a.download='review.json';a.click()}}</script>"""
open("demo/index.html","w").write(page); print(len(cards),"cards")
