"""Networks: a graph transformer encoder shared by Controller and Builder."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .morph import MAX_SLOTS, N_BUILD_KINDS, N_MAX, N_SCALES, STATIC_DIM
from .sim import OBS_DIM, TASKS

NEG = -1e9
BUILDER_IN = STATIC_DIM + 1 + len(TASKS)
STOP = N_MAX  # parent index meaning "finish the design"


def mlp(sizes, last_scale: float = 1.0) -> nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.Tanh())
    with torch.no_grad():
        layers[-1].weight.mul_(last_scale)
        layers[-1].bias.zero_()
    return nn.Sequential(*layers)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        # Learned attention bias per tree distance, so structure shapes attention.
        self.dist_bias = nn.Embedding(N_MAX, heads)
        nn.init.zeros_(self.dist_bias.weight)

    def forward(self, x, mask, dist):
        b, n, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, n, 3, self.heads, d // self.heads) \
            .permute(2, 0, 3, 1, 4)
        att = q @ k.transpose(-1, -2) / math.sqrt(d // self.heads)
        att = att + self.dist_bias(dist).permute(0, 3, 1, 2)
        att = att.masked_fill(~mask[:, None, None, :], NEG)
        out = (F.softmax(att, dim=-1) @ v).transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(out)
        return x + self.ff(self.ln2(x))


class GraphEncoder(nn.Module):
    """Tokens are robot parts; attention sees every part, biased by tree distance."""

    def __init__(self, in_dim: int, dim: int, layers: int, heads: int = 4):
        super().__init__()
        self.inp = nn.Linear(in_dim, dim)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        self.out = nn.LayerNorm(dim)

    def forward(self, x, mask, dist):
        h = self.inp(x)
        for block in self.blocks:
            h = block(h, mask, dist)
        h = self.out(h) * mask[..., None]
        count = mask.sum(1, keepdim=True).clamp(min=1)
        mean = h.sum(1) / count
        peak = h.masked_fill(~mask[..., None], NEG).max(1).values
        return h, torch.cat([mean, peak], dim=-1)


class Controller(nn.Module):
    """Shared motor policy: one command per actuated part, plus a value."""

    def __init__(self, dim: int = 64, layers: int = 3):
        super().__init__()
        self.enc = GraphEncoder(OBS_DIM, dim, layers)
        self.mu = mlp([dim, dim, 1], last_scale=0.1)
        self.v = mlp([2 * dim, dim, 1])
        self.log_std = nn.Parameter(torch.full((1,), -0.7))

    def forward(self, obs, mask, dist):
        h, g = self.enc(obs, mask, dist)
        return self.mu(h).squeeze(-1), self.v(g).squeeze(-1)

    def _logp(self, mu, action, act_mask):
        std = self.log_std.exp()
        lp = -0.5 * ((action - mu) / std) ** 2 - self.log_std - 0.5 * math.log(2 * math.pi)
        return (lp * act_mask).sum(-1)

    @torch.no_grad()
    def act(self, obs, mask, dist, act_mask, deterministic: bool = False):
        mu, value = self(obs, mask, dist)
        action = mu if deterministic else mu + self.log_std.exp() * torch.randn_like(mu)
        action = action * act_mask
        return action, self._logp(mu, action, act_mask), value

    def evaluate(self, obs, mask, dist, act_mask, action):
        mu, value = self(obs, mask, dist)
        entropy = (0.5 + 0.5 * math.log(2 * math.pi) + self.log_std).expand(len(mu))
        return self._logp(mu, action, act_mask), entropy, value


class Builder(nn.Module):
    """Autoregressive design policy: parent (or STOP) -> slot -> kind -> scale.

    Each later choice is conditioned on, and masked by, the earlier ones, so
    the sampled tuple is always a legal attachment.
    """

    def __init__(self, dim: int = 128, layers: int = 2):
        super().__init__()
        self.enc = GraphEncoder(BUILDER_IN, dim, layers)
        self.glob = nn.Sequential(nn.Linear(2 * dim, dim), nn.Tanh())
        self.parent_head = mlp([2 * dim, dim, 1], 0.1)
        self.stop_head = mlp([dim, dim, 1], 0.1)
        self.slot_emb = nn.Embedding(MAX_SLOTS, dim)
        self.kind_emb = nn.Embedding(N_BUILD_KINDS, dim)
        self.slot_head = mlp([2 * dim, dim, MAX_SLOTS], 0.1)
        self.kind_head = mlp([3 * dim, dim, N_BUILD_KINDS], 0.1)
        self.scale_head = mlp([4 * dim, dim, N_SCALES], 0.1)
        self.v = mlp([dim, dim, 1])

    @staticmethod
    def _pick(logits, mask, given, greedy):
        dist = torch.distributions.Categorical(logits=logits.masked_fill(~mask, NEG))
        if given is None:
            given = dist.probs.argmax(-1) if greedy else dist.sample()
        return given, dist.log_prob(given), dist.entropy()

    def forward(self, feats, mask, dist, valid, allow_stop, action=None, greedy=False):
        """Sample (action=None) or score (action given) one construction step.

        valid: bool [B, N_MAX, MAX_SLOTS, N_BUILD_KINDS, N_SCALES].
        Returns action [B, 4], log-prob [B], entropy [B], value [B].
        """
        h, pooled = self.enc(feats, mask, dist)
        g = self.glob(pooled)
        rows = torch.arange(len(h))
        given = (lambda i: None) if action is None else (lambda i: action[:, i])

        p_logits = torch.cat([
            self.parent_head(torch.cat([h, g[:, None].expand_as(h)], -1)).squeeze(-1),
            self.stop_head(g)], dim=-1)
        p_mask = torch.cat([valid.flatten(2).any(-1), allow_stop[:, None]], dim=-1)
        parent, lp, ent = self._pick(p_logits, p_mask, given(0), greedy)
        go = parent != STOP
        pi = parent.clamp(max=N_MAX - 1)
        hp, vp = h[rows, pi], valid[rows, pi]  # vp: [B, S, K, C]
        stopped = ~go[:, None]  # stopped rows get a dummy all-true mask

        slot, lp_s, ent_s = self._pick(
            self.slot_head(torch.cat([hp, g], -1)),
            vp.flatten(2).any(-1) | stopped, given(1), greedy)
        vs = vp[rows, slot]
        es = self.slot_emb(slot)
        kind, lp_k, ent_k = self._pick(
            self.kind_head(torch.cat([hp, g, es], -1)),
            vs.any(-1) | stopped, given(2), greedy)
        scale, lp_c, ent_c = self._pick(
            self.scale_head(torch.cat([hp, g, es, self.kind_emb(kind)], -1)),
            vs[rows, kind] | stopped, given(3), greedy)

        lp = lp + go * (lp_s + lp_k + lp_c)
        ent = ent + go * (ent_s + ent_k + ent_c)
        out = torch.stack([parent, slot, kind, scale], dim=-1)
        return out, lp, ent, self.v(g).squeeze(-1)


def get_state(model: nn.Module) -> dict:
    """Weights as numpy arrays: cheap to send to worker processes."""
    return {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}


def set_state(model: nn.Module, state: dict) -> None:
    model.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()})
