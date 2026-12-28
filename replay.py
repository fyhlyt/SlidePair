"""Recompute the assignment experiment, rate curve and medians from archived data."""
from pathlib import Path
import json
import numpy as np
from routing import select, macro, EXPERT, PAIR_EXPERT

ROOT = Path(__file__).resolve().parent
SEEDS = (18, 42, 2026)
RATES = (0, 5, 10, 20, 30, 40, 50, 100)

def replay(data, assignment="C", cap=False, percent=20):
    event = data["event"]
    screen = data["post_screen" if assignment in "AB" else "screener"].copy()
    dual = assignment in "BD"
    expert = data["pair_expert" if dual else "expert"]
    ix = select(event, screen[:, 3], percent, PAIR_EXPERT if dual else EXPERT, cap)
    screen[ix] = expert[ix]
    return macro(event, screen), len(ix)

def summary(ds):
    sets = []
    for seed in SEEDS:
        with np.load(ROOT / f"cache/{ds}_{seed}.npz") as z:
            sets.append(dict(z))
    for cap in (False, True):
        for method in "ABCD":
            scores, calls = zip(*(replay(d, method, cap) for d in sets))
            print(ds, "Cap" if cap else "Rate", method, *("%.2f"%x for x in scores),
                  "mean %.2f"%np.mean(scores), "calls", calls[0])
    for rate in RATES:
        scores = [replay(d, percent=rate)[0] for d in sets]
        print(ds, rate, "mean %.2f SD %.2f"%(np.mean(scores),np.std(scores,ddof=1)))
    for path in sorted((ROOT/"timing").glob(ds+"_*.json")):
        data = json.loads(path.read_text())
        for mode, runs in data["times"].items():
            a = np.array(runs)
            assert (a[:,3:] == 0).all()
            sec = np.median(a[:,0])
            print(path.stem, mode, "%.3f s %.3f ms/tile %.0f MiB"%
                  (sec, 1000*sec/data["n"], a[:,1].max()))

if __name__ == "__main__":
    for dataset in ("GVLM","HHDL"):
        summary(dataset)
