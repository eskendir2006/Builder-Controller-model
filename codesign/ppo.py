"""Controller rollouts, PPO update, and the jobs run by worker processes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .models import Controller, get_state, set_state
from .sim import Sim, SimConfig


@dataclass
class PPOConfig:
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatch: int = 1024
    lr: float = 3e-4
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    target_kl: float = 0.05


def run_episodes(model: Controller, episodes, sim_cfg: SimConfig,
                 deterministic: bool = False, record: bool = False,
                 ppo: PPOConfig | None = None, trace_every: int = 0) -> dict:
    """Run `episodes` = [(design, task, seed), ...] in lockstep to completion.

    With record=True also returns a PPO batch with advantages and returns.
    With trace_every=k also returns every k-th step's inputs and the action
    taken, as targets for distillation (see `distill_update`).
    Hitting the step limit counts as termination (time left is observed).
    """
    sims = [Sim(d, task, seed, sim_cfg) for d, task, seed in episodes]
    mask = torch.from_numpy(np.stack([s.design.node_mask() for s in sims]))
    act_mask = torch.from_numpy(np.stack([s.act_mask for s in sims]))
    dist = torch.from_numpy(np.stack([s.design.tree_dist() for s in sims]))
    logs = [{"obs": [], "act": [], "logp": [], "val": [], "rew": []} for _ in sims]
    trace = {"obs": [], "act": [], "mask": [], "act_mask": [], "dist": []}

    active = list(range(len(sims)))
    while active:
        obs = np.stack([sims[i].obs() for i in active])
        idx = torch.as_tensor(active)
        action, logp, value = model.act(torch.from_numpy(obs), mask[idx], dist[idx],
                                        act_mask[idx], deterministic)
        action = action.numpy()
        still = []
        for j, i in enumerate(active):
            if trace_every and sims[i].t % trace_every == 0:
                trace["obs"].append(obs[j])
                trace["act"].append(action[j].astype(np.float32))
                trace["mask"].append(mask[i].numpy())
                trace["act_mask"].append(act_mask[i].numpy())
                trace["dist"].append(dist[i].numpy().astype(np.int8))
            reward, done = sims[i].step(action[j])
            if record:
                log = logs[i]
                log["obs"].append(obs[j])
                log["act"].append(action[j])
                log["logp"].append(float(logp[j]))
                log["val"].append(float(value[j]))
                log["rew"].append(reward)
            if not done:
                still.append(i)
        active = still

    out = {
        "scores": np.array([s.score for s in sims]),
        **({"trace": {k: np.stack(v) for k, v in trace.items()}}
           if trace_every and trace["obs"] else {}),
        "success": np.array([s.success for s in sims]),
        "exploded": np.array([s.exploded for s in sims]),
        "steps": np.array([s.t for s in sims]),
    }
    if record:
        cfg = ppo or PPOConfig()
        parts = {k: [] for k in ("obs", "act", "logp", "adv", "ret", "mask", "act_mask", "dist")}
        for i, log in enumerate(logs):
            rew = np.asarray(log["rew"], dtype=np.float32)
            val = np.asarray(log["val"], dtype=np.float32)
            adv = np.zeros_like(rew)
            last = 0.0
            for t in range(len(rew) - 1, -1, -1):
                nxt = val[t + 1] if t + 1 < len(rew) else 0.0
                last = rew[t] + cfg.gamma * nxt - val[t] + cfg.gamma * cfg.lam * last
                adv[t] = last
            steps = len(rew)
            parts["obs"].append(np.stack(log["obs"]))
            parts["act"].append(np.stack(log["act"]).astype(np.float32))
            parts["logp"].append(np.asarray(log["logp"], dtype=np.float32))
            parts["adv"].append(adv)
            parts["ret"].append(adv + val)
            parts["mask"].append(np.repeat(mask[i:i + 1].numpy(), steps, 0))
            parts["act_mask"].append(np.repeat(act_mask[i:i + 1].numpy(), steps, 0))
            parts["dist"].append(np.repeat(dist[i:i + 1].numpy().astype(np.int8), steps, 0))
        out["batch"] = {k: np.concatenate(v) for k, v in parts.items()}
    return out


def distill_update(model: Controller, opt: torch.optim.Optimizer, trace: dict,
                   epochs: int = 2, minibatch: int = 1024, max_grad_norm: float = 0.5) -> float:
    """Pull the model's mean action towards a teacher's on the teacher's states.

    Loss: squared error over actuated parts, averaged per actuated part.
    Returns the loss of the last minibatch.
    """
    obs = torch.from_numpy(trace["obs"])
    target = torch.from_numpy(trace["act"])
    mask = torch.from_numpy(trace["mask"])
    act_mask = torch.from_numpy(trace["act_mask"]).float()
    dist = torch.from_numpy(trace["dist"]).long()
    n, loss = len(obs), torch.tensor(0.0)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, minibatch):
            i = perm[start:start + minibatch]
            mu, _ = model(obs[i], mask[i], dist[i])
            err = ((mu - target[i]) * act_mask[i]) ** 2
            loss = err.sum() / act_mask[i].sum().clamp(min=1.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            opt.step()
    return float(loss.detach())


def merge_batches(batches) -> dict:
    return {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}


def ppo_update(model: Controller, opt: torch.optim.Optimizer, batch: dict,
               cfg: PPOConfig) -> dict:
    obs = torch.from_numpy(batch["obs"])
    act = torch.from_numpy(batch["act"])
    old_logp = torch.from_numpy(batch["logp"])
    adv = torch.from_numpy(batch["adv"])
    ret = torch.from_numpy(batch["ret"])
    mask = torch.from_numpy(batch["mask"])
    act_mask = torch.from_numpy(batch["act_mask"])
    dist = torch.from_numpy(batch["dist"]).long()
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    n = len(obs)
    kl = 0.0
    stats = {}
    for _ in range(cfg.epochs):
        perm = torch.randperm(n)
        kls = []
        for start in range(0, n, cfg.minibatch):
            i = perm[start:start + cfg.minibatch]
            logp, entropy, value = model.evaluate(obs[i], mask[i], dist[i], act_mask[i], act[i])
            log_ratio = logp - old_logp[i]
            ratio = log_ratio.exp()
            pg = -torch.min(ratio * adv[i],
                            ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv[i]).mean()
            vf = 0.5 * (value - ret[i]).pow(2).mean()
            loss = pg + cfg.vf_coef * vf - cfg.ent_coef * entropy.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
            kls.append((ratio - 1 - log_ratio).mean().item())
            stats = {"pg": pg.item(), "vf": vf.item()}
        kl = float(np.mean(kls))
        if kl > cfg.target_kl:
            break
    stats["kl"] = kl
    stats["samples"] = n
    return stats


# ------------------------------------------------------------ worker jobs --
# Each worker process keeps one Controller and reloads weights per job.

_worker_models: dict = {}


def init_worker():
    torch.set_num_threads(1)


def _model(model_cfg, state) -> Controller:
    if model_cfg not in _worker_models:
        _worker_models[model_cfg] = Controller(*model_cfg)
    model = _worker_models[model_cfg]
    set_state(model, state)
    return model


def job_eval(state, model_cfg, episodes, sim_cfg):
    """Deterministic scores of the given controller on `episodes`, and steps used."""
    res = run_episodes(_model(model_cfg, state), episodes, sim_cfg, deterministic=True)
    return res["scores"], int(res["steps"].sum())


def job_collect(state, model_cfg, episodes, sim_cfg, ppo_cfg, seed):
    """Stochastic rollouts for a shared-controller update."""
    torch.manual_seed(seed)
    res = run_episodes(_model(model_cfg, state), episodes, sim_cfg, record=True, ppo=ppo_cfg)
    return res["batch"], res["scores"]


def job_finetune(state, model_cfg, design, task, n_updates, n_envs, seed, eval_seeds,
                 sim_cfg, ppo_cfg, return_state=False, trace_every=0):
    """Adapt a private copy of the controller to one design, then score it.

    The copy is discarded afterwards, so a candidate's score never depends on
    which other candidates were evaluated before it.
    """
    torch.manual_seed(seed)
    model = _model(model_cfg, state)
    opt = torch.optim.Adam(model.parameters(), lr=ppo_cfg.lr)
    rng = np.random.default_rng(seed)
    curve = []
    steps = 0
    for _ in range(n_updates):
        episodes = [(design, task, int(s)) for s in rng.integers(0, 10 ** 9, n_envs)]
        res = run_episodes(model, episodes, sim_cfg, record=True, ppo=ppo_cfg)
        curve.append(float(res["scores"].mean()))
        steps += int(res["steps"].sum())
        ppo_update(model, opt, res["batch"], ppo_cfg)
    res = run_episodes(model, [(design, task, s) for s in eval_seeds], sim_cfg,
                       deterministic=True, trace_every=trace_every)
    steps += int(res["steps"].sum())
    out = {"scores": res["scores"], "curve": curve, "steps": steps,
           "success": float(res["success"].mean()), "exploded": int(res["exploded"].sum())}
    if return_state:
        out["state"] = get_state(model)
    if "trace" in res:
        out["trace"] = res["trace"]
    return out
