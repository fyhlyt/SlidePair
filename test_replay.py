import numpy as np
from replay import ROOT, SEEDS, replay
from routing import select

assert select(["a"]*5+[ "b"]*4,[1]*9).tolist()==[0]
for ds,means in [("GVLM",[72.87,73.85,75.94,77.23,72.87,71.13,75.94,74.81]),
                 ("HHDL",[84.57,83.52,84.89,83.78,84.57,83.06,84.89,83.51])]:
    result=[]
    for seed in SEEDS:
        with np.load(ROOT/f"cache/{ds}_{seed}.npz") as d:
            result.append([replay(d,m,c)[0] for c in [False,True] for m in "ABCD"])
    np.testing.assert_allclose(np.mean(result,axis=0),means,atol=.005)
print("Table II and stable ties passed")
