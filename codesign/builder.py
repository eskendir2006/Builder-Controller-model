"""Builder rollouts (design construction episodes) and the Builder PPO update."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .models import BUILDER_IN, STOP, Builder
from .morph import N_MAX, STATIC_DIM, Design


@dataclass
class BuilderConfig:
    lr: float = 3e-4
    clip: float = 0.2
    epochs: int = 4
    ent_coef: float = 0.02  # starting value; adapted towards target_entropy
    vf_coef: float = 0.5
    bc_coef: float = 0.3  # weight of imitating the archive's best designs
    max_grad_norm: float = 0.5
    target_kl: float = 0.02  # stop the update's epochs early past this; 0 disables
    target_entropy: float = 2.0  # nats per construction step; 0 keeps ent_coef fixed
    ent_rate: float = 0.25  # multiplicative step of the entropy coefficient
    ent_coef_max: float = 1.0


class EntropyControl:
    """Raises the entropy bonus when the Builder's entropy falls below target.

    A fixed bonus lets the policy collapse onto a few designs once one of them
    keeps winning; this one pushes back harder the longer entropy stays low.
    It never goes below the starting `ent_coef`: letting it decay while entropy
    is still high leaves no bonus at the moment collapse begins.
    """

    def __init__(self, cfg: BuilderConfig):
        self.cfg = cfg
        self.coef = cfg.ent_coef

    def update(self, entropy: float) -> float:
        cfg = self.cfg
        if cfg.target_entropy > 0:
            step = cfg.ent_rate if entropy < cfg.target_entropy else -cfg.ent_rate
            self.coef = float(np.clip(self.coef * np.exp(step), cfg.ent_coef, cfg.ent_coef_max))
        return self.coef


def builder_inputs(design: Design, task_id: int):
    """(features, node mask, tree distance, valid additions, may stop)."""
    feats = np.zeros((N_MAX, BUILDER_IN), dtype=np.float32)
    feats[:, :STATIC_DIM] = design.static_features()
    feats[:design.n, STATIC_DIM] = (N_MAX - design.n) / N_MAX
    feats[:design.n, STATIC_DIM + 1 + task_id] = 1.0
    valid = design.valid_mask()
    # A robot needs at least one part besides the chassis.
    allow_stop = design.n >= 2 or not valid.any()
    return feats, design.node_mask(), design.tree_dist(), valid, allow_stop


def sample_designs(model: Builder, task_id: int, n: int, greedy: bool = False):
    """Build `n` designs. Returns (designs, trajectory of every decision)."""
    designs = [Design() for _ in range(n)]
    keys = ("feats", "mask", "dist", "valid", "allow_stop", "action", "logp", "value", "idx")
    traj = {k: [] for k in keys}
    active = list(range(n))
    while active:
        inputs = [builder_inputs(designs[i], task_id) for i in active]
        feats, mask, dist, valid, allow_stop = (np.stack(x) for x in zip(*inputs))
        with torch.no_grad():
            action, logp, _, value = model(
                torch.from_numpy(feats), torch.from_numpy(mask), torch.from_numpy(dist),
                torch.from_numpy(valid), torch.from_numpy(allow_stop), greedy=greedy)
        for name, arr in (("feats", feats), ("mask", mask), ("dist", dist), ("valid", valid),
                          ("allow_stop", allow_stop), ("action", action.numpy()),
                          ("logp", logp.numpy()), ("value", value.numpy()),
                          ("idx", np.array(active))):
            traj[name].append(arr)
        still = []
        for j, i in enumerate(active):
            parent, slot, kind, scale = (int(v) for v in action[j])
            if parent == STOP:
                continue
            designs[i] = designs[i].add(parent, slot, kind + 1, scale)
            if designs[i].n < N_MAX:
                still.append(i)
        active = still
    return designs, {k: np.concatenate(v) for k, v in traj.items()}


def construction_steps(designs, task_id: int) -> dict:
    """The decisions that build each design, as inputs and actions to imitate."""
    keys = ("feats", "mask", "dist", "valid", "allow_stop", "action")
    out = {k: [] for k in keys}
    for target in designs:
        design = Design()
        steps = [(p, s, k - 1, c) for p, s, k, c in target.nodes()]
        if target.n < N_MAX:
            steps.append((STOP, 0, 0, 0))
        for step in steps:
            for key, value in zip(keys, builder_inputs(design, task_id) + (step,)):
                out[key].append(value)
            if step[0] != STOP:
                design = design.add(step[0], step[1], step[2] + 1, step[3])
    return {k: np.stack(v) if k != "action" else np.array(v, dtype=np.int64)
            for k, v in out.items()}


def update_builder(model: Builder, opt: torch.optim.Optimizer, traj: dict,
                   rewards: np.ndarray, cfg: BuilderConfig, weights=None,
                   ent: EntropyControl | None = None) -> dict:
    """PPO on whole construction episodes; the only reward is the final one.

    weights: per-design loss weight, e.g. 1/copies so a design proposed ten
    times pulls no harder than one proposed once. ent: adaptive entropy bonus.
    """
    idx = torch.from_numpy(traj["idx"])
    ret = torch.as_tensor(rewards, dtype=torch.float32)[idx]
    w = torch.ones(len(rewards)) if weights is None else torch.as_tensor(weights,
                                                                          dtype=torch.float32)
    w = w[idx]
    w = w / w.sum()
                   rewards: np.ndarray, cfg: BuilderConfig, elites: dict | None = None) -> dict:
    """PPO on whole construction episodes; the only reward is the final one."""
    ret = torch.as_tensor(rewards, dtype=torch.float32)[torch.from_numpy(traj["idx"])]
    feats = torch.from_numpy(traj["feats"])
    mask = torch.from_numpy(traj["mask"])
    dist = torch.from_numpy(traj["dist"])
    valid = torch.from_numpy(traj["valid"])
    allow_stop = torch.from_numpy(traj["allow_stop"])
    action = torch.from_numpy(traj["action"])
    old_logp = torch.from_numpy(traj["logp"])
    adv = ret - torch.from_numpy(traj["value"])
    mean = (w * adv).sum()
    adv = (adv - mean) / ((w * (adv - mean) ** 2).sum().sqrt() + 1e-8)
    coef = ent.coef if ent is not None else cfg.ent_coef
    stats = {"epochs": 0, "kl": 0.0}
    for epoch in range(cfg.epochs):
        _, logp, entropy, value = model(feats, mask, dist, valid, allow_stop, action=action)
        log_ratio = logp - old_logp
        kl = float(((log_ratio.exp() - 1) - log_ratio).mean().detach())
        if epoch == 0:
            stats["entropy"] = float(entropy.mean().detach())
        if cfg.target_kl > 0 and kl > cfg.target_kl:
            break
        ratio = log_ratio.exp()
        pg = -(w * torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv)).sum()
        vf = 0.5 * (w * (value - ret).pow(2)).sum()
        loss = pg + cfg.vf_coef * vf - coef * (w * entropy).sum()
        ratio = (logp - old_logp).exp()
        pg = -torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv).mean()
        vf = 0.5 * (value - ret).pow(2).mean()
        loss = pg + cfg.vf_coef * vf - cfg.ent_coef * entropy.mean()
        if elites is not None and cfg.bc_coef > 0:
            _, elite_logp, _, _ = model(
                *(torch.from_numpy(elites[k]) for k in
                  ("feats", "mask", "dist", "valid", "allow_stop")),
                action=torch.from_numpy(elites["action"]))
            loss = loss - cfg.bc_coef * elite_logp.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        opt.step()
        stats.update({"pg": pg.item(), "vf": vf.item(), "kl": kl, "epochs": epoch + 1})
    stats["ent_coef"] = coef
    if ent is not None:
        ent.update(stats["entropy"])
    return stats
