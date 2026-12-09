"""Human-voice detection with Silero VAD (ONNX, MIT licence). One of two voice detectors evaluated in triage/; the other is pyannote/segmentation-3.0 (see triage/scripts/05_pyannote_vad.py)."""
import numpy as np, onnxruntime as ort
class SileroVAD:
    def __init__(self,path="triage/data/silero_vad.onnx"):
        o=ort.SessionOptions(); o.inter_op_num_threads=1; o.intra_op_num_threads=1; self.s=ort.InferenceSession(path,o,providers=["CPUExecutionProvider"])
    def probs(self,x16k):
        """x16k float32 mono at 16 kHz -> speech probability per 32 ms frame (512 samples)."""
        n=len(x16k)//512; st=np.zeros((2,1,128),np.float32); ctx=np.zeros((1,64),np.float32); sr=np.array(16000,dtype=np.int64); out=np.zeros(n,np.float32)
        for i in range(n):
            fr=x16k[i*512:(i+1)*512][None].astype(np.float32); inp=np.concatenate([ctx,fr],1)
            y,st=self.s.run(None,{"input":inp,"state":st,"sr":sr}); out[i]=y[0,0]; ctx=inp[:,-64:]
        return out
