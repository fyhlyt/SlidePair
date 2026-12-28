import hashlib
import time
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F


def metric(c):
    tp,fp,fn,tn=map(int,c);n=tp+fp+fn+tn
    div=lambda x,y:x/y if y else None
    po=(tp+tn)/n if n else 0
    pe=((tp+fp)*(tp+fn)+(fn+tn)*(fp+tn))/n**2 if n else 0
    return dict(TP=tp,FP=fp,FN=fn,TN=tn,IoU=div(tp,tp+fp+fn),F1=div(2*tp,2*tp+fp+fn),Precision=div(tp,tp+fp),Recall=div(tp,tp+fn),Specificity=div(tn,tn+fp),OA=po,Kappa=div(po-pe,1-pe),balanced_accuracy=((tp/(tp+fn))+(tn/(tn+fp)))/2 if tp+fn and tn+fp else None)


@torch.inference_mode()
def evaluate(net,loader,extended=False):
    net.eval();events=defaultdict(lambda:torch.zeros(4,device='cuda',dtype=torch.int64))
    hp=torch.zeros(2048,device='cuda',dtype=torch.float64);hn=torch.zeros_like(hp)
    cal=torch.zeros(15,3,device='cuda',dtype=torch.float64);brier=0.;pixels=0;bound={}
    def edge(x):return x & ~(1-F.max_pool2d(1-x.float(),3,1,1)).bool()
    for b in loader:
        a=b['before'].cuda(non_blocking=True);x=b['after'].cuda(non_blocking=True);v=b['valid'].cuda(non_blocking=True).bool();y=b['label'].cuda(non_blocking=True).bool()
        with torch.autocast('cuda',dtype=torch.bfloat16):z=net(a,x,v.float())
        assert torch.isfinite(z).all(), 'Nonfinite evaluation output'
        pred=z>=0
        counts=torch.stack([(pred&y&v).sum((1,2,3)),(pred&~y&v).sum((1,2,3)),(~pred&y&v).sum((1,2,3)),(~pred&~y&v).sum((1,2,3))],1)
        for j,e in enumerate(b['event']):events[e]+=counts[j]
        if not extended:continue
        pp=z.float().sigmoid()[v];tt=y[v];idx=(pp*2047).long()
        hp+=torch.bincount(idx[tt],minlength=2048);hn+=torch.bincount(idx[~tt],minlength=2048)
        cb=(pp*15).long().clamp_max(14)
        cal[:,0]+=torch.bincount(cb,minlength=15);cal[:,1]+=torch.bincount(cb,weights=pp.double(),minlength=15);cal[:,2]+=torch.bincount(cb,weights=tt.double(),minlength=15)
        brier+=((pp-tt.float())**2).sum().item();pixels+=pp.numel()
        interior=(1-F.max_pool2d(1-v.float(),7,1,3)).bool();p=edge(pred)&interior;t=edge(y)&interior
        np_=F.max_pool2d(p.float(),5,1,2)>0;nt=F.max_pool2d(t.float(),5,1,2)>0
        bc=torch.stack([(p&nt).sum((1,2,3)),p.sum((1,2,3)),(t&np_).sum((1,2,3)),t.sum((1,2,3))],1).cpu().numpy()
        for e,t in zip(b['event'],bc):bound[e]=bound.get(e,np.zeros(4,dtype=np.int64))+t
    per={e:metric(c.tolist()) for e,c in events.items()}
    micro=metric(sum(events.values()).tolist())
    result=dict(micro=micro,events=per,event_macro={k:float(np.mean([m[k] for m in per.values() if m[k] is not None])) for k in micro if k not in ['TP','FP','FN','TN'] and any(m[k] is not None for m in per.values())},threshold=.5)
    result['macro_iou']=result['event_macro']['IoU']
    if extended:
        pos=hp.flip(0).cumsum(0);neg=hn.flip(0).cumsum(0);rec=pos/pos[-1].clamp_min(1);prec=pos/(pos+neg).clamp_min(1)
        result.update(PR_AUC_AP_histogram2048=(prec*torch.diff(rec,prepend=rec.new_zeros(1))).sum().item(),ROC_AUC_histogram2048=torch.trapezoid(rec,neg/neg[-1].clamp_min(1)).item(),Brier=brier/max(pixels,1),ECE_15bins=(cal[:,1]-cal[:,2]).abs().sum().item()/max(pixels,1),valid_pixels=pixels)
        def bf(c):
            p=c[0]/c[1] if c[1] else 0.;r=c[2]/c[3] if c[3] else 0.
            return dict(Precision=p,Recall=r,F1=2*p*r/(p+r) if p+r else 0.)
        result['boundary_tolerance_pixels']=2
        result['boundary_per_event']={e:bf(c) for e,c in bound.items()}
        result['boundary_micro']=bf(sum(bound.values()))
        result['boundary_event_macro_F1']=float(np.mean([m['F1'] for m in result['boundary_per_event'].values()]))
    return result
