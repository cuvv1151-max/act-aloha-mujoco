"""ACT, Action Chunking with Transformers (Zhao et al., RSS 2023, arXiv 2304.13705), written out in PyTorch.

    image  -> ResNet18 -> 15 x 20 = 300 image tokens --+
    joints -> one token -------------------------------+-> Transformer encoder -> Transformer decoder -> k actions
    latent -> one token -------------------------------+       (4 layers)        (k queries, 1 layer)

During training a second Transformer encoder reads the demonstrated actions and gives the latent, as in a
conditional variational autoencoder (CVAE). When the policy runs, the latent is zero.

Sizes follow the authors' code. Their decoder has seven layers but only the first one's output is used
(https://github.com/tonyzhaozh/act, detr_vae.py takes hs[0]); LeRobot therefore builds one, and so does this file.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Config:
    chunk: int = 100            # actions predicted at once
    cvae: bool = True           # False: no encoder of the demonstrated actions, the latent is always zero
    width: int = 512
    heads: int = 8
    hidden: int = 3200
    encoder: int = 4
    decoder: int = 1
    latent: int = 32
    dropout: float = .1
    kl: float = 10.             # weight of the KL term
    height: int = 480
    image_width: int = 640


# ---------------------------------------------------------------- ResNet18, with torchvision's parameter names

class FrozenNorm(nn.Module):
    """Batch normalisation with fixed statistics: batches of 8 are too small to estimate them."""

    def __init__(self, n):
        super().__init__()
        for name, value in (("weight", 1.), ("bias", 0.), ("running_mean", 0.), ("running_var", 1.)):
            self.register_buffer(name, torch.full((n,), value))

    def forward(self, x):
        return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, training=False)


class Block(nn.Module):
    def __init__(self, a, b, stride):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(a, b, 3, stride, 1, bias=False), FrozenNorm(b)
        self.conv2, self.bn2 = nn.Conv2d(b, b, 3, 1, 1, bias=False), FrozenNorm(b)
        self.downsample = nn.Sequential(nn.Conv2d(a, b, 1, stride, bias=False), FrozenNorm(b)) if a != b or stride > 1 else nn.Identity()

    def forward(self, x):
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))+self.downsample(x))


class ResNet18(nn.Module):
    """Everything up to the last feature map: 512 channels at 1/32 of the image size."""

    def __init__(self):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False), FrozenNorm(64)
        for i, (a, b, stride) in enumerate(((64, 64, 1), (64, 128, 2), (128, 256, 2), (256, 512, 2)), 1):
            setattr(self, f"layer{i}", nn.Sequential(Block(a, b, stride), Block(b, b, 1)))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 3, 2, 1)
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))

    def load_imagenet(self, state):
        state = {k: v for k, v in state.items() if not k.startswith("fc.") and not k.endswith("num_batches_tracked")}
        self.load_state_dict(state)


# ---------------------------------------------------------------- Transformer: positions are added in every layer

class Feed(nn.Sequential):
    def __init__(self, c):
        super().__init__(nn.Linear(c.width, c.hidden), nn.ReLU(), nn.Dropout(c.dropout), nn.Linear(c.hidden, c.width))


class EncoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attend, self.feed = nn.MultiheadAttention(c.width, c.heads, c.dropout, batch_first=True), Feed(c)
        self.norm1, self.norm2, self.drop = nn.LayerNorm(c.width), nn.LayerNorm(c.width), nn.Dropout(c.dropout)

    def forward(self, x, place, skip=None):
        x = self.norm1(x+self.drop(self.attend(x+place, x+place, x, key_padding_mask=skip, need_weights=False)[0]))
        return self.norm2(x+self.drop(self.feed(x)))


class DecoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.own = nn.MultiheadAttention(c.width, c.heads, c.dropout, batch_first=True)
        self.cross = nn.MultiheadAttention(c.width, c.heads, c.dropout, batch_first=True)
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(c.width) for _ in range(3))
        self.feed, self.drop = Feed(c), nn.Dropout(c.dropout)

    def forward(self, x, query, memory, place):
        x = self.norm1(x+self.drop(self.own(x+query, x+query, x, need_weights=False)[0]))
        x = self.norm2(x+self.drop(self.cross(x+query, memory+place, memory, need_weights=False)[0]))
        return self.norm3(x+self.drop(self.feed(x)))


def waves(position, width):
    """Sine and cosine of the positions at width / 2 frequencies."""
    speed = 10000**(-torch.arange(0, width, 2, dtype=torch.float32)/width)
    angle = position[..., None].float()*speed
    return torch.stack([angle.sin(), angle.cos()], -1).flatten(-2)


def grid(height, width, channels):
    """Two-dimensional positions of the image tokens, row by row, as in DETR."""
    y = (torch.arange(height)+1)/height*2*math.pi
    x = (torch.arange(width)+1)/width*2*math.pi
    y, x = waves(y, channels//2), waves(x, channels//2)
    return torch.cat([y[:, None].expand(-1, width, -1), x[None].expand(height, -1, -1)], -1).flatten(0, 1)


class ACT(nn.Module):
    def __init__(self, config=Config(), joints=14):
        super().__init__()
        self.config = c = config
        if c.cvae:
            self.recognise = nn.ModuleList(EncoderLayer(c) for _ in range(c.encoder))
            self.summary = nn.Parameter(torch.randn(1, 1, c.width))                # the CLS token
            self.see_joints, self.see_actions = nn.Linear(joints, c.width), nn.Linear(joints, c.width)
            self.to_latent = nn.Linear(c.width, 2*c.latent)
            self.register_buffer("order", waves(torch.arange(c.chunk+2), c.width)[None], persistent=False)
        self.eye = ResNet18()
        self.squeeze = nn.Conv2d(512, c.width, 1)
        self.from_joints, self.from_latent = nn.Linear(joints, c.width), nn.Linear(c.latent, c.width)
        self.own_place = nn.Parameter(torch.randn(1, 2, c.width))
        self.register_buffer("image_place", grid(math.ceil(c.height/32), math.ceil(c.image_width/32), c.width)[None], persistent=False)
        self.encoder = nn.ModuleList(EncoderLayer(c) for _ in range(c.encoder))
        self.decoder = nn.ModuleList(DecoderLayer(c) for _ in range(c.decoder))
        self.query = nn.Parameter(torch.randn(1, c.chunk, c.width))
        self.norm, self.head = nn.LayerNorm(c.width), nn.Linear(c.width, joints)
        for stack in (self.encoder, self.decoder):                                 # DETR's initialisation
            for p in stack.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
        for name, value in (("joints_mean", 0.), ("joints_std", 1.), ("actions_mean", 0.), ("actions_std", 1.)):
            self.register_buffer(name, torch.full((joints,), value))
        self.register_buffer("colour_mean", torch.tensor([.485, .456, .406])[:, None, None], persistent=False)
        self.register_buffer("colour_std", torch.tensor([.229, .224, .225])[:, None, None], persistent=False)

    def latent(self, joints, actions, skip):
        """Mean and log variance of the latent, from the demonstrated actions."""
        b = len(joints)
        x = torch.cat([self.summary.expand(b, -1, -1), self.see_joints(joints)[:, None], self.see_actions(actions)], 1)
        skip = torch.cat([skip.new_zeros(b, 2), skip], 1)
        for layer in self.recognise:
            x = layer(x, self.order, skip)
        return self.to_latent(x[:, 0]).float().chunk(2, 1)

    def forward(self, image, joints, actions=None, skip=None):
        """image: (b, h, w, 3) bytes; joints and actions in their own units. Without actions the latent is zero.

        Returns the k actions, scaled to zero mean and unit variance, and (mean, log variance) of the latent or None."""
        joints, code = (joints-self.joints_mean)/self.joints_std, None
        z = joints.new_zeros(len(joints), self.config.latent)
        if actions is not None and self.config.cvae:
            code = self.latent(joints, self.scale(actions), skip)
            z = code[0]+torch.randn_like(code[0])*(code[1]/2).exp()
        image = (image.permute(0, 3, 1, 2).float()/255-self.colour_mean)/self.colour_std
        seen = self.squeeze(self.eye(image)).flatten(2).transpose(1, 2)
        x = torch.cat([self.from_latent(z)[:, None], self.from_joints(joints)[:, None], seen], 1)
        place = torch.cat([self.own_place, self.image_place], 1)
        for layer in self.encoder:
            x = layer(x, place)
        y = torch.zeros_like(self.query).expand(len(joints), -1, -1)
        for layer in self.decoder:
            y = layer(y, self.query, x, place)
        return self.head(self.norm(y)), code

    def scale(self, actions):
        return (actions-self.actions_mean)/self.actions_std

    def loss(self, image, joints, actions, skip):
        """L1 between predicted and demonstrated actions, steps after the episode's end left out, and the KL term."""
        guess, code = self(image, joints, actions, skip)
        l1 = ((guess.float()-self.scale(actions)).abs()*~skip[..., None]).mean()
        if code is None:
            return l1, l1, l1.new_zeros(())
        mean, log = code
        kl = (-.5*(1+log-mean**2-log.exp())).sum(1).mean()
        return l1+self.config.kl*kl, l1, kl

    @torch.no_grad()
    def act(self, image, joints):
        """The next k actions in their own units, for a batch."""
        return self(image, joints)[0].float()*self.actions_std+self.actions_mean
