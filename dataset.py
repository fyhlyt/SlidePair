import json, random
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch.utils.data import Dataset


class Tiles(Dataset):
    def __init__(self,root,role,augment=False):
        assert role in ('train','dev'), 'Test access is disabled in this trainer'
        self.root=Path(root); self.role=role; self.augment=augment
        self.manifest=json.loads((self.root/(role+'.json')).read_text())
        assert self.manifest['role']==role
        self.kind=self.manifest['dataset']; self.rows=self.manifest['rows']
        self.rgb_mean=np.array([.485,.456,.406],np.float32)
        self.rgb_std=np.array([.229,.224,.225],np.float32)
        if self.kind=='mm': self.stats=json.loads((self.root/'normalization.json').read_text())
        self.cache={}; self.positive=[]; self.valid_fraction=[]
        for r in self.rows:
            with np.load(self.root/r['file'],allow_pickle=False) as d:
                a={k:d[k].copy() for k in ('A','B','label','valid')}
            assert set(np.unique(a['label']))<={0,1}, 'Expected processed binary mask'
            assert a['valid'].sum()>0
            for k in ('A','B'): assert np.isfinite(a[k]).all()
            self.positive.append(bool((a['label']*a['valid']).sum()))
            self.valid_fraction.append(float(a['valid'].mean()))
            self.cache[r['file']]=a
        events=Counter(r['event'] for r in self.rows)
        foreground=Counter(r['event'] for r,p in zip(self.rows,self.positive) if p)
        # Event-uniform mixture: half all valid tiles, half foreground tiles when available.
        self.weights=[]
        for r,p,v in zip(self.rows,self.positive,self.valid_fraction):
            e=r['event']; f=foreground[e]
            self.weights.append((.5/events[e]+(.5/f if p and f else 0) if f else 1/events[e])*max(v,.05))

    def __len__(self): return len(self.rows)

    def normalize(self,x):
        x=x.astype(np.float32)
        if self.kind=='rgb': return (x/255-self.rgb_mean)/self.rgb_std
        # MS order B2,B3,B4,B8 -> RGB,NIR; retain VV,VH in author product encoding.
        rgb=(x[:,:,[2,1,0]]/255-self.rgb_mean)/self.rgb_std
        other=(x[:,:,3:6]-np.asarray(self.stats['mean'][3:6],np.float32))/np.asarray(self.stats['std'][3:6],np.float32)
        return np.concatenate([rgb,other],-1)

    def __getitem__(self,i):
        r=self.rows[i]; a=self.cache[r['file']]
        z=[a[k] for k in ('A','B','label','valid')]
        if self.augment:
            k=random.randrange(4); z=[np.rot90(q,k,axes=(0,1)) for q in z]
            if random.random()<.5: z=[np.flip(q,axis=1) for q in z]
        before,after,y,v=z
        before=self.normalize(before); after=self.normalize(after)
        if self.augment:
            # Small independent optical exposure variations, no temporal swap.
            for x in (before,after):
                if random.random()<.3: x[:,:,:3]=x[:,:,:3]*random.uniform(.95,1.05)+random.uniform(-.05,.05)
        before=before*v[:,:,None]; after=after*v[:,:,None]
        t=lambda x: torch.from_numpy(np.ascontiguousarray(x)).float()
        return dict(before=t(before).permute(2,0,1),after=t(after).permute(2,0,1),
                    label=t(y)[None],valid=t(v)[None],event=r['event'])


def audit(root):
    root = Path(root)
    manifests = {r:json.loads((root/(r+'.json')).read_text()) for r in ('train','dev','test')}
    events = {r:{x['event'] for x in m['rows']} for r,m in manifests.items()}
    files = {r:{x['file'] for x in m['rows']} for r,m in manifests.items()}
    for a,b in [('train','dev'),('train','test'),('dev','test')]:
        assert not events[a]&events[b], (a,b,'event overlap')
        assert not files[a]&files[b], (a,b,'tile overlap')
    return {r:dict(events=sorted(events[r]), tiles=len(manifests[r]['rows'])) for r in manifests}
