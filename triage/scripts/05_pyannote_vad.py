"""Human-voice detection with pyannote/segmentation-3.0 (gated HF model; token read from HF_TOKEN or a local token file, never printed).
Writes triage/results/raw/vadpy_stream{s}.npy: float16 array of shape (600,) = fraction of pyannote output frames
with any-speaker probability > 0.5 inside each 3 s window (same window grid as the BirdNET pass in 03_detect.py).
Resumable per stream. Runs in the /tmp/pa venv (torch + pyannote.audio 4.2.0)."""
import os, sys, time, pathlib
import numpy as np
os.environ.setdefault("HF_TOKEN", open("/tmp/hf_token.txt").read().strip() if os.path.exists("/tmp/hf_token.txt") else "")
import torch, scipy.io.wavfile as wf, scipy.signal as sg
from pyannote.audio import Model, Inference

def main():
    t0 = time.time()
    model = Model.from_pretrained("pyannote/segmentation-3.0")   # 3 speaker channels, powerset_max 2
    inf = Inference(model, window="sliding", duration=10.0, step=10.0)
    outdir = pathlib.Path("triage/results/raw"); outdir.mkdir(parents=True, exist_ok=True)
    frame_dur = 10.0 / 589.0  # measured: 589 frames per 10 s chunk (~16.98 ms)
    for s in range(10):
        g = outdir / f"vadpy_stream{s}.npy"
        if g.exists():
            continue
        sr, x = wf.read(f"triage/data/streams/stream{s}.wav")
        x16 = sg.resample_poly(x.astype(np.float32) / 32768, 1, 3)  # 48 kHz -> 16 kHz
        frac = np.zeros(600, np.float32)
        # process in 60 s pieces to bound memory
        for c in range(30):
            piece = x16[c * 16_000 * 60:(c + 1) * 16_000 * 60]
            if len(piece) == 0:
                break
            out = inf({"waveform": torch.from_numpy(piece)[None].float(), "sample_rate": 16000})
            data = np.asarray(out)                       # (n_chunks, 589, 3) speaker-activity probs
            p = data.reshape(-1, data.shape[-1])
            speech = p.max(axis=1) > 0.5
            nch = data.shape[0]
            times = (np.arange(nch)[:, None] * 10.0 + (np.arange(589) + 0.5) * frame_dur).ravel() + c * 60.0
            w = np.minimum((times // 3).astype(int), 599)
            tot = np.bincount(w, minlength=600)
            sp = np.bincount(w, weights=speech.astype(np.float32), minlength=600)
            frac += np.divide(sp, tot, out=np.zeros(600, np.float32), where=tot > 0) * (tot > 0)
        # pieces align exactly on 3 s window boundaries (60 s = 20 windows), so contributions don't overlap
        np.save(g, frac.astype(np.float16))
        print("stream", s, "done", round(time.time() - t0), "s", flush=True)
    print("COMPLETE")

if __name__ == "__main__":
    main()
