from infer import torch, np, Screener, Expert, run
torch.set_num_threads(1)
torch.manual_seed(18)
a=np.zeros((256,256,3),dtype=np.uint8)
v=np.ones((256,256),dtype=bool)
v[:5]=False
s,e=Screener().eval(),Expert().eval()
assert sum(p.numel() for p in s.parameters())==246817
m,ix=run([{"event":"a"}]*5,lambda i:(a,a,v),s,e,"cpu",batch=5)
assert ix.tolist()==[0] and m.shape==(5,256,256) and not m[:,:5].any()
print("Synthetic two-stage inference passed")
