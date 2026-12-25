"""HFCE-Net. Inputs are recent readings, historical readings, a mask and two run features."""
import math

import torch
from torch import nn
from torch.nn import functional as F

RECENT, HISTORY, BLOCK = 30, 70, 10
WINDOW = RECENT + HISTORY
BLOCKS = HISTORY // BLOCK
MEMBERS, DIM, RANK = 8, 224, 8


class SensorBlock(nn.Module):
    """Pre-normalized four-head attention over the 14 sensors."""

    def __init__(self, d=32):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(.15), nn.Linear(4 * d, d)
        )
        self.drop = nn.Dropout(.15)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(b, n, 3, 4, d // 4).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-1, -2) / math.sqrt(d // 4)
        attn = self.drop(scores.softmax(-1))
        x = x + self.drop(self.proj((attn @ v).transpose(1, 2).reshape(b, n, d)))
        return x + self.drop(self.ff(self.n2(x)))


class CrossLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(DIM)
        self.down = nn.Linear(DIM, RANK)
        self.up = nn.Linear(RANK, DIM)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, base, current):
        delta = self.up(F.gelu(self.down(self.norm(current)))).tanh()
        return current + base * delta


class HFCENet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(RECENT, 64), nn.GELU(), nn.Dropout(.15), nn.Linear(64, 32)
        )
        self.sensor_id = nn.Parameter(torch.randn(14, 32) * .02)
        self.age = nn.Linear(2, 32)
        self.history_encoder = nn.Sequential(
            nn.Linear(22, 64), nn.GELU(), nn.Dropout(.15), nn.Linear(64, 32)
        )
        self.query = nn.Linear(32, 32)
        self.key = nn.Linear(32, 32)
        self.value = nn.Linear(32, 32)
        self.qnorm = nn.LayerNorm(32)
        self.history_output = nn.Linear(32, 32, bias=False)
        self.blocks = nn.Sequential(SensorBlock(), SensorBlock())
        self.token_out = nn.Linear(32, 16)
        self.head = nn.Sequential(
            nn.Linear(DIM, 128), nn.GELU(), nn.Dropout(.15),
            nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1)
        )

        # Preserve the initialization order and RNG stream of the original training runs.
        rng = torch.get_rng_state()
        dims = [(DIM, 128), (128, 64), (64, 1)]
        self.fast_r = nn.ParameterList([nn.Parameter(torch.ones(MEMBERS, a)) for a, _ in dims])
        self.fast_s = nn.ParameterList([nn.Parameter(torch.ones(MEMBERS, b)) for _, b in dims])
        nn.init.normal_(self.fast_r[0], 0, 1)
        self.conditioner = nn.Sequential(
            nn.LayerNorm(66), nn.Linear(66, 16), nn.GELU(), nn.Linear(16, MEMBERS * DIM)
        )
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)
        torch.set_rng_state(rng)
        self.cross_layers = nn.ModuleList([CrossLayer() for _ in range(2)])
        torch.set_rng_state(rng)

    def encode(self, x, past, valid, age):
        # [B,30,14], [B,70,14], [B,70], [B,2].
        b = len(x)
        recent = self.encoder(x.transpose(1, 2)) + self.sensor_id
        recent = recent + self.age(age)[:, None]
        clean = torch.where(valid[..., None].bool(), past, torch.zeros_like(past))
        patch = clean.reshape(b, BLOCKS, BLOCK, 14).permute(0, 3, 1, 2)
        mask = valid.reshape(b, BLOCKS, BLOCK)
        times = torch.arange(WINDOW - 1, RECENT - 1, -1, device=x.device, dtype=x.dtype)
        times = times.reshape(BLOCKS, BLOCK)
        lag = (mask * times).sum(-1) / mask.sum(-1).clamp_min(1) / WINDOW
        fraction = mask.mean(-1)
        inputs = torch.cat([
            patch, mask[:, None].expand(-1, 14, -1, -1),
            lag[:, None, :, None].expand(-1, 14, -1, -1),
            fraction[:, None, :, None].expand(-1, 14, -1, -1)
        ], -1)
        memory = self.history_encoder(inputs)
        present = (mask.sum(-1) > 0)[:, None]
        q = self.query(self.qnorm(recent))
        scores = (q[:, :, None] * self.key(memory)).sum(-1) / math.sqrt(32)
        attention = scores.masked_fill(~present, -1e4).softmax(-1) * present
        attention = attention / attention.sum(-1, keepdim=True).clamp_min(1e-8)
        residual = self.history_output((attention[..., None] * self.value(memory)).sum(2))

        # Without a valid historical block, use the dispersion of current sensor states.
        spread = recent.std(dim=1, unbiased=False)
        historical = torch.where((valid.sum(1) > 0)[:, None], residual.mean(1), spread)
        context = torch.cat([recent.mean(1), historical, age], 1)
        features = self.token_out(self.blocks(recent + residual)).flatten(1)
        return features, context

    def head_members(self, features, context):
        delta = .1 * self.conditioner(context).reshape(-1, MEMBERS, DIM).tanh()
        h = features[:, None].expand(-1, MEMBERS, -1)
        for i, layer_index in enumerate([0, 3, 5]):
            r = self.fast_r[i][None]
            if i == 0:
                r = r * (1 + delta)
            layer = self.head[layer_index]
            h = F.linear(h * r, layer.weight, None) * self.fast_s[i][None] + layer.bias
            if i < 2:
                h = self.head[layer_index + 1](h)
                if i == 0:
                    h = self.head[2](h)
        return h.squeeze(-1).sigmoid()

    def forward(self, x, past, valid, age, return_members=False):
        features, context = self.encode(x, past, valid, age)
        crossed = features
        for layer in self.cross_layers:
            crossed = layer(features, crossed)
        members = self.head_members(crossed, context)
        return members if return_members else members.mean(1)
