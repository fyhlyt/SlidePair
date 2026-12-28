import torch
from torch import nn
from torch.nn import functional as F

def conv(a, b, k=3, s=1, groups=1):
    return nn.Sequential(nn.Conv2d(a, b, k, s, k // 2, groups=groups, bias=False), nn.GroupNorm(min(8, b), b), nn.SiLU())

class Block(nn.Module):

    def __init__(self, a, b, s):
        super().__init__()
        self.body = nn.Sequential(conv(a, a, s=s, groups=a), conv(a, b, 1), conv(b, b, groups=b), conv(b, b, 1))
        self.skip = conv(a, b, 1, s) if s != 1 or a != b else nn.Identity()

    def forward(self, x):
        return self.body(x) + self.skip(x)

class Screener(nn.Module):

    def __init__(self, terms=2):
        super().__init__()
        self.stem = conv(3, 24, s=2)
        self.stages = nn.ModuleList([Block(24, 32, 2), Block(32, 64, 2), Block(64, 128, 2), Block(128, 192, 2)])
        self.fuse = nn.ModuleList([nn.Sequential(conv(terms * c, 64, 1), conv(64, 64, groups=64), conv(64, 64, 1)) for c in [32, 64, 128, 192]])
        self.refine = nn.ModuleList([nn.Sequential(conv(64, 64, groups=64), conv(64, 64, 1)) for _ in range(3)])
        self.head = nn.Sequential(conv(64, 32), nn.Conv2d(32, 1, 1))

    def encode(self, x):
        x = self.stem(x)
        out = []
        for m in self.stages:
            x = m(x)
            out.append(x)
        return out

    def forward(self, a, b):
        fa = self.encode(a)
        fb = self.encode(b)
        fs = [m(torch.cat([x, y], 1)) for x, y, m in zip(fa, fb, self.fuse)]
        x = fs[-1]
        for m, skip in zip(self.refine, reversed(fs[:-1])):
            x = m(F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False) + skip)
        return F.interpolate(self.head(x), size=a.shape[-2:], mode='bilinear', align_corners=False)
from torchvision.models import swin_s

def resize(x, ref):
    return F.interpolate(x, size=ref.shape[-2:], mode='bilinear', align_corners=False)

def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.GELU(), nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.GELU())

class Expert(nn.Module):

    def __init__(self, backbone_weights=None, *, feature_encoder=None):
        super().__init__()
        self.uses_feature_encoder = feature_encoder is not None
        if self.uses_feature_encoder:
            self.encoder = feature_encoder
        else:
            backbone = swin_s(weights=None)
            if backbone_weights:
                state = torch.load(backbone_weights, map_location='cpu', weights_only=True)
                backbone.load_state_dict(state, strict=True)
            self.encoder = backbone.features
        self.shallow = block(3, 32)
        self.semantic = nn.ModuleList([block(768 + 384, 256), block(256 + 192, 128), block(128 + 96, 64), block(64 + 32, 32)])
        self.single_head = nn.Conv2d(32, 1, 1)

    def encode(self, x):
        if self.uses_feature_encoder:
            return self.encoder(x)
        fs = []
        for i, m in enumerate(self.encoder):
            x = m(x)
            if i in (1, 3, 5, 7):
                fs.append(x.permute(0, 3, 1, 2).contiguous())
        return fs

    def forward(self, after):
        if after.ndim != 4 or after.shape[1] != 3:
            raise ValueError('after must be N,3,H,W RGB')
        if not torch.isfinite(after).all():
            raise ValueError('nonfinite post image')
        h, w = after.shape[-2:]
        pad = (0, -w % 32, 0, -h % 32)
        b = F.pad(after, pad)
        fb = self.encode(b)
        x = fb[-1]
        semantic_quarter = None
        for j, (m, skip) in enumerate(zip(self.semantic, [fb[2], fb[1], fb[0], self.shallow(b)])):
            x = m(torch.cat([resize(x, skip), skip], 1))
            if j == 2:
                semantic_quarter = x
        zs = self.single_head(x)
        return zs[..., :h, :w]
