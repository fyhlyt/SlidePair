from models import Screener, Expert, conv, block, torch, nn, F
from pathlib import Path

def bce_dice(z,y,v):
    z=z.float(); y=y.float(); v=v.float()
    p=z.sigmoid()*v; t=y*v
    return (F.binary_cross_entropy_with_logits(z,y,reduction='none')*v).sum()/v.sum().clamp_min(1)+1-(2*(p*t).sum()+1)/(p.sum()+t.sum()+1)


class StoredExpert(Expert):
    def __init__(self):
        super().__init__(Path(__file__).parent/'swin_s-5e29d889.pth')
        # Match the stored checkpoint. The extra modules never run in post-only mode.
        self.proj = nn.ModuleList([nn.Conv2d(c,64,1) for c in [96,192,384,768]])
        self.fusion = nn.ModuleList([block(192,64) for _ in range(4)])
        self.fpn = nn.ModuleList([block(64,64) for _ in range(3)])
        self.semantic_proj = nn.Conv2d(64,32,1)
        self.context = block(64+32+1+1,64)
        self.residual = nn.Conv2d(64,1,1)
        self.gate = nn.Conv2d(64,1,1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.stage = 'joint'


        for name, module in self.named_children():
            if name not in ('encoder','shallow','semantic','single_head'):
                module.requires_grad_(False)

class Model(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.single=c['architecture']=='anchor_single'
        if self.single:
            self.net=StoredExpert()
        else:
            self.net=Screener(4)
            # Match original initialization order before the two-input adaptation.
            # The full-width construction is implemented by the training factory.
            for f,ch in zip(self.net.fuse,[32,64,128,192]):
                f[0]=conv(2*ch,64,1)
        self.provenance={'architecture':c['architecture']}

    def forward(self,a,b,v=None):
        return self.net(b) if self.single else self.net(a,b)

    def loss(self,z,y,v):
        return bce_dice(z,y,v)

    def deployment_state(self):
        return {k:v.detach().cpu() for k,v in self.state_dict().items()}
