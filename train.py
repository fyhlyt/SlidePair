"""Full fixed-budget training; test labels never enter this process."""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import signal
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,WeightedRandomSampler
from dataset import Tiles,audit
from round_models import Model
from metrics import evaluate

P=Path(__file__).resolve().parent
R=P


def atomic(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False));tmp.replace(path)


def save(path,obj):
    tmp=path.with_suffix('.pt.tmp');torch.save(obj,tmp);tmp.replace(path)


def setup(seed):
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--probe',action='store_true');ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    c=json.loads(Path(args.config).read_text());setup(c['seed']);out=R/'runs'/c['name']
    if not args.probe:
        out.mkdir(parents=True,exist_ok=True)
        assert not (out/'metadata.json').exists() or args.resume,'Refuse overwrite'
    net=Model(c).cuda();parameters=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(parameters,lr=c['lr'],weight_decay=.01)
    if args.probe:
        torch.cuda.reset_peak_memory_stats();start=time.time()
        for _ in range(3):
            net.train();a=torch.randn(c['physical_batch'],3,256,256,device='cuda');b=torch.randn_like(a);v=torch.ones_like(a[:,:1]);y=(torch.rand_like(v)>.8).float()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):z=net(a,b,v);loss=net.loss(z,y,v)
            assert z.shape==y.shape and torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True);opt.step()
        net.eval()
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):z=net(a,b,v)
        assert z.shape==y.shape and torch.isfinite(z).all()
        torch.cuda.synchronize()
        probe=dict(status='passed',architecture=c['architecture'],parameters=sum(p.numel() for p in net.parameters()),trainable_parameters=sum(p.numel() for p in parameters),deployment_parameters=sum(p.numel() for n,p in net.named_parameters() if not n.startswith('teacher.')),physical_batch=c['physical_batch'],peak_MiB=torch.cuda.max_memory_allocated()/2**20,seconds=time.time()-start,provenance=net.provenance,test_access=False)
        (P/'probes').mkdir(exist_ok=True)
        atomic(P/'probes'/f"{c['architecture']}.json",probe);print(json.dumps(probe),flush=True);return
    data=R/'data'/c['dataset'];a=audit(data);atomic(out/'split_audit.json',a)
    hashes={r:hashlib.sha256((data/(r+'.json')).read_bytes()).hexdigest() for r in ('train','dev')}
    train=Tiles(data,'train',True);dev=Tiles(data,'dev');gen=torch.Generator().manual_seed(c['seed'])
    batch=c['physical_batch'];acc=c['effective_batch']//batch;assert batch*acc==c['effective_batch']
    options=dict(num_workers=c['workers'],pin_memory=True,persistent_workers=c['workers']>0)
    if c['workers']:options['prefetch_factor']=2
    sampler=WeightedRandomSampler(train.weights,c['eval_every']*c['effective_batch'],replacement=True,generator=gen)
    loader=DataLoader(train,batch_size=batch,sampler=sampler,drop_last=True,**options)
    devloader=DataLoader(dev,batch_size=min(batch,8),shuffle=False,**options)
    md=dict(config=c,manifest_hashes=hashes,provenance=net.provenance,total_parameters=sum(p.numel() for p in net.parameters()),trainable_parameters=sum(p.numel() for p in parameters),deployment_parameters=sum(p.numel() for n,p in net.named_parameters() if not n.startswith('teacher.')),torch=torch.__version__,gpu=torch.cuda.get_device_name(),test_access=False,amp='bfloat16',source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in P.glob('*.py')})
    atomic(out/'metadata.json',md)
    step=0;best=-1.;best_step=0;stop=[False];start=time.time()
    def stopped(sig,frame):stop[0]=True
    signal.signal(signal.SIGTERM,stopped);signal.signal(signal.SIGINT,stopped)
    if args.resume:
        ck=torch.load(out/'last.pt',map_location='cpu',weights_only=False);assert ck['config']==c and ck['manifest_hashes']==hashes
        net.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);step=ck['step'];best=ck['best'];best_step=ck['best_step']
        random.setstate(ck['python_rng']);np.random.set_state(ck['numpy_rng']);torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state_all(ck['cuda_rng']);gen.set_state(ck['sampler_rng']);del ck
    def ckpt():
        return dict(model=net.state_dict(),optimizer=opt.state_dict(),config=c,manifest_hashes=hashes,step=step,best=best,best_step=best_step,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),sampler_rng=gen.get_state())
    atomic(out/'status.json',dict(status='running',pid=os.getpid(),step=step,max_steps=c['max_steps'],test_access=False))
    print(json.dumps(dict(event='start',**md)),flush=True)
    while step<c['max_steps'] and not stop[0]:
        net.train();loss_sum=0.;n=0;opt.zero_grad(set_to_none=True)
        for micro,b in enumerate(loader):
            ratio=min((step+1)/300,1)*.5*(1+math.cos(math.pi*step/c['max_steps']))
            for g in opt.param_groups:g['lr']=g.get('base_lr',c['lr'])*ratio
            x=b['before'].cuda(non_blocking=True);y=b['after'].cuda(non_blocking=True);target=b['label'].cuda(non_blocking=True);valid=b['valid'].cuda(non_blocking=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):z=net(x,y,valid);loss=net.loss(z,target,valid)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
            (loss/acc).backward();loss_sum+=loss.item();n+=1
            if (micro+1)%acc:continue
            torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True);step+=1
            if step==1 or step%20==0:
                progress=dict(step=step,max_steps=c['max_steps'],loss=loss_sum/n,elapsed_seconds=time.time()-start,peak_gpu_MiB=torch.cuda.max_memory_allocated()/2**20)
                atomic(out/'progress.json',progress);print(json.dumps(progress),flush=True)
            if step>=c['max_steps'] or stop[0]:break
        if stop[0]:save(out/'last.pt',ckpt());break
        result=evaluate(net,devloader);score=result['macro_iou']
        if score>best:
            best=score;best_step=step
            save(out/'best.pt',dict(model=net.deployment_state(),config=c,step=step,manifest_hashes=hashes,dev=result))
        if shutil.disk_usage(R).free<2*1024**3:raise RuntimeError('Disk reserve <2GiB; refusing checkpoint pressure')
        save(out/'last.pt',ckpt())
        row=dict(step=step,dev=result,loss=loss_sum/n,seconds=time.time()-start)
        with (out/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        atomic(out/'status.json',dict(status='running',pid=os.getpid(),step=step,max_steps=c['max_steps'],best_macro_iou=best,best_step=best_step,test_access=False));print(json.dumps(row),flush=True)
    if not stop[0]:
        # Final-only weights replace this new run's resumable optimizer checkpoint.
        save(out/'last.pt',dict(model=net.deployment_state(),config=c,step=step,manifest_hashes=hashes,training_complete=True))
    atomic(out/'status.json',dict(status='stopped' if stop[0] else 'completed',pid=os.getpid(),step=step,max_steps=c['max_steps'],best_macro_iou=best,best_step=best_step,test_access=False,early_stopping=False,seconds=time.time()-start))


if __name__=='__main__':main()
