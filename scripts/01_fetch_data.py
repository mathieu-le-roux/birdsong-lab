"""Build the evaluation manifest from GBIF-hosted iNaturalist research-grade sound observations.
Only CC0-1.0 and CC-BY-4.0 recordings are kept. Audio is downloaded locally and never redistributed in the repo.
Deterministic: fixed seed, cap of N recordings per observer to limit pseudo-replication."""
import json, urllib.request, urllib.parse, csv, random, subprocess, os, sys, time, pathlib
SEED=20261208; PER_SPECIES=25; MAX_PER_AUTHOR=3; MAXDUR=90; MINDUR=2
G="https://api.gbif.org/v1/occurrence/search"
INAT="50c9509d-22c7-4a22-a47d-8c48425ef4a7"
TARGET={"Turdus merula":"Common Blackbird","Erithacus rubecula":"European Robin","Parus major":"Great Tit",
        "Fringilla coelebs":"Common Chaffinch","Turdus philomelos":"Song Thrush",
        "Cyanistes caeruleus":"Eurasian Blue Tit","Phylloscopus collybita":"Common Chiffchaff",
        "Sylvia atricapilla":"Eurasian Blackcap","Troglodytes troglodytes":"Eurasian Wren","Columba palumbus":"Common Wood Pigeon"}
OK={"http://creativecommons.org/publicdomain/zero/1.0/":"CC0-1.0","http://creativecommons.org/licenses/by/4.0/":"CC-BY-4.0",
    "http://creativecommons.org/licenses/by/4.0/legalcode":"CC-BY-4.0","http://creativecommons.org/publicdomain/zero/1.0/legalcode":"CC0-1.0"}
rng=random.Random(SEED); out=pathlib.Path("data"); (out/"audio").mkdir(parents=True,exist_ok=True)
rows=[]
for sp,common in TARGET.items():
    pool=[]
    for lic in ("CC0_1_0","CC_BY_4_0"):
        for off in range(0,600,300):
            q=urllib.parse.urlencode(dict(datasetKey=INAT,scientificName=sp,mediaType="Sound",license=lic,continent="EUROPE",limit=300,offset=off))
            d=json.load(urllib.request.urlopen(f"{G}?{q}",timeout=60))
            for r in d["results"]:
                if r.get("taxonRank")!="SPECIES" or r.get("scientificName","").split(" ")[:2]!=sp.split(" "): continue
                snd=[m for m in r.get("media",[]) if m.get("type")=="Sound"]
                if not snd: continue
                L=OK.get(snd[0].get("license","")); 
                if not L: continue
                pool.append(dict(gbif_key=r["key"],species=sp,common=common,licence=L,author=snd[0].get("creator") or r.get("recordedBy") or "unknown",
                  url=snd[0]["identifier"],source=r.get("references") or "",lat=r.get("decimalLatitude"),lon=r.get("decimalLongitude"),date=(r.get("eventDate") or "")[:10]))
            if d.get("endOfRecords"): break
    pool.sort(key=lambda x:x["gbif_key"]); rng.shuffle(pool)
    per={}; chosen=[]
    for p in pool:
        if per.get(p["author"],0)>=MAX_PER_AUTHOR: continue
        # download + duration check
        ext=os.path.splitext(p["url"].split("?")[0])[1] or ".wav"
        f=out/"audio"/f"{p['gbif_key']}{ext}"
        if not f.exists():
            subprocess.run(["curl","-s","-m","90","-L","-o",str(f),p["url"]])
        try: dur=float(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration","-of","csv=p=0",str(f)],text=True).strip())
        except Exception: f.unlink(missing_ok=True); continue
        if not (MINDUR<=dur<=MAXDUR): f.unlink(missing_ok=True); continue
        p["file"]=str(f); p["duration_s"]=round(dur,2); per[p["author"]]=per.get(p["author"],0)+1; chosen.append(p)
        if len(chosen)>=PER_SPECIES: break
    print(sp,len(pool),"pool ->",len(chosen),flush=True); rows+=chosen
# group-wise dev/test split by author (no author in both splits)
authors=sorted({r["author"] for r in rows}); rng.shuffle(authors)
dev={a for i,a in enumerate(authors) if i%2==0}
for r in rows: r["split"]="dev" if r["author"] in dev else "test"
with open("data/manifest.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(len(rows),"files; dev",sum(r["split"]=="dev" for r in rows),"test",sum(r["split"]=="test" for r in rows))
