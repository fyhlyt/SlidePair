"""SlidePair inference and optional CUDA timing for the two stages and cascade."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
import numpy as np
from models import Screener, Expert
from routing import select

def load(model, path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("net."): v for k, v in state.get("model", state).items()}
    if isinstance(model, Expert):
        # Remove only the inactive legacy temporal modules.
        unused = ("proj.", "fusion.", "fpn.", "semantic_proj.", "context.", "residual.", "gate.")
        state = {k:v for k,v in state.items() if not k.startswith(unused)}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()

@torch.inference_mode()
def run(rows, get, screen, expert, device, mode="SlidePair", batch=16):
    n = len(rows)
    masks = np.empty((n,256,256), dtype=bool)
    entropy = np.zeros(n)
    mean = torch.tensor([.485,.456,.406],device=device)
    std = torch.tensor([.229,.224,.225],device=device)
    def predict(ids, review):
        for start in range(0,len(ids),batch):
            ix = ids[start:start+batch]
            raw = [get(i) for i in ix]
            def tensor(k):
                return torch.from_numpy(np.stack([s[k] for s in raw])).to(device).float()
            valid = tensor(2)[:,None]
            def rgb(k):
                return ((tensor(k)/255-mean)/std).permute(0,3,1,2).contiguous()*valid
            post = rgb(1)
            z = (expert(post) if review else screen(rgb(0),post)).float()
            if mode == "SlidePair" and not review:
                p = z.sigmoid().clamp(1e-6,1-1e-6)
                h = -p*p.log()-(1-p)*(1-p).log()
                entropy[ix] = ((h*valid).sum((1,2,3))/valid.sum((1,2,3)).clamp_min(1)).cpu().numpy()
            masks[ix] = ((z>=0)&valid.bool())[:,0].cpu().numpy()
    all_ids = np.arange(n)
    predict(all_ids,mode=="Expert")
    chosen = all_ids if mode=="Expert" else all_ids[:0]
    if mode=="SlidePair":
        chosen = select([r["event"] for r in rows],entropy)
        predict(chosen,True)
    return masks,chosen

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest",type=Path)
    parser.add_argument("root",type=Path)
    parser.add_argument("--screener")
    parser.add_argument("--expert")
    parser.add_argument("--mode",choices=["Screener","Expert","SlidePair"],default="SlidePair")
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    parser.add_argument("--benchmark",action="store_true")
    parser.add_argument("--output",default="predictions.npz")
    a = parser.parse_args()
    if a.benchmark and a.device!="cuda":
        parser.error("Timing requires CUDA")
    if (a.mode!="Expert" and not a.screener) or (a.mode!="Screener" and not a.expert):
        parser.error("Missing checkpoint for requested mode")
    torch.set_num_threads(1)
    rows=json.loads(a.manifest.read_text())
    screen=load(Screener(),a.screener,a.device) if a.mode!="Expert" else None
    expert=load(Expert(),a.expert,a.device) if a.mode!="Screener" else None
    def disk(i):
        with np.load(a.root/rows[i]["file"]) as z:
            return None if a.mode=="Expert" else z["A"],z["B"],z["valid"]
    def predict(get):
        return run(rows,get,screen,expert,a.device,a.mode)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=a.device=="cuda"):
        if not a.benchmark:
            base,ix=predict(disk)
        else:
            cache=list(map(disk,range(len(rows))))
            base,ix=predict(cache.__getitem__)
            for name,reps in [("ram",5),("npz",3),("once4",5)]:
                times=[]
                for _ in range(reps):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start=time.perf_counter()
                    if name=="once4":
                        with ThreadPoolExecutor(4) as pool:
                            raw=list(pool.map(disk,range(len(rows))))
                        out,j=predict(raw.__getitem__)
                    else:
                        out,j=predict(disk if name=="npz" else cache.__getitem__)
                    torch.cuda.synchronize()
                    times.append(time.perf_counter()-start)
                    assert np.array_equal(base,out) and np.array_equal(ix,j)
                    if name=="once4":
                        del raw
                print(name,times,np.median(times),torch.cuda.max_memory_allocated()/2**20)
    np.savez_compressed(a.output,masks=base,selected=ix)

if __name__=="__main__":
    main()
