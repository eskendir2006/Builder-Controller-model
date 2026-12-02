"""Bilevel co-design training loop.

Each outer iteration:
  1. the Builder proposes a batch of designs;
  2. every unique design is screened zero-shot with the shared Controller;
  3. the most promising (plus a few random ones) are each adapted on a private
     copy of the Controller, in parallel, then scored on fixed held-out seeds;
  4. the Builder is updated on rank-normalised fitness;
  5. the shared Controller is trained on a mix of candidates, archive elites
     and random designs.

Run:  python -m codesign.train --task hurdle --out runs/hurdle_ppo
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch

from .builder import BuilderConfig, construction_steps, sample_designs, update_builder
from .models import Builder, Controller, get_state
from .morph import Design, mutate, random_design
from .ppo import (PPOConfig, init_worker, job_collect, job_eval, job_finetune,
                  merge_batches, ppo_update)
from .sim import TASKS, SimConfig

EVAL_SEED = 1_000_000_000  # training seeds are drawn below this
FINAL_SEED = 2_000_000_000


@dataclass
class TrainConfig:
    task: str = "hurdle"
    builder: str = "ppo"  # ppo | random | evo
    seed: int = 0
    out: str = "runs/default"
    workers: int = 8  # each worker holds its own PyTorch import (a few hundred MB)
    n_outer: int = 40
    batch_designs: int = 48
    n_promote: int = 12  # designs adapted per iteration
    n_explore: int = 3  # of those, picked at random rather than by screening
    n_reeval: int = 2  # archive elites re-scored per iteration
    screen_episodes: int = 4
    eval_episodes: int = 8
    inner_updates: int = 8
    inner_envs: int = 8
    shared_updates: int = 6
    shared_episodes: int = 56
    pretrain_updates: int = 30
    pretrained: str = ""  # controller weights to start from instead of pre-training
    k_std: float = 0.5  # fitness = mean - k_std * std - part_cost * parts
    part_cost: float = 2.0
    mix_candidates: float = 0.5
    mix_archive: float = 0.3
    cache_ttl: int = 10  # iterations an adapted score stays trusted
    reward: str = "utility"  # utility (top-heavy) | rank
    n_imitate: int = 6  # archive elites the Builder is pulled towards (0 disables)
    final_top: int = 5
    final_updates: int = 24
    final_episodes: int = 32
    dim: int = 64
    layers: int = 3


def fitness(scores, design: Design, cfg: TrainConfig) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    return float(scores.mean() - cfg.k_std * scores.std() - cfg.part_cost * (design.n - 1))


def centered_ranks(values) -> np.ndarray:
    """Map values to [-1, 1] by rank; ties share their average rank."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2 or np.all(values == values[0]):
        return np.zeros(len(values), dtype=np.float32)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    ranks[order] = np.arange(len(values))
    for v in np.unique(values):
        tie = values == v
        ranks[tie] = ranks[tie].mean()
    return (2.0 * ranks / (len(values) - 1) - 1.0).astype(np.float32)


def top_utilities(values) -> np.ndarray:
    """Top-heavy rank weights in [-1, 1]: only the better half earns credit.

    Plain ranks treat the step from worst to median like the step from median
    to best, which lets a reliable mediocre design outweigh a rare excellent one.
    """
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if n < 2 or np.all(values == values[0]):
        return np.zeros(n, dtype=np.float32)
    order = np.argsort(-values, kind="stable")
    raw = np.maximum(0.0, np.log(n / 2 + 1) - np.log(np.arange(1, n + 1)))
    util = np.empty(n)
    util[order] = raw
    for v in np.unique(values):
        tie = values == v
        util[tie] = util[tie].mean()
    util = util / util.max()
    return (2.0 * util - 1.0).astype(np.float32)


class Archive:
    """Best design found per behaviour cell (parts, wheels, limbs, spring)."""

    def __init__(self):
        self.cells: dict = {}

    def consider(self, design: Design, fit: float, it: int, scores) -> bool:
        cell = design.descriptor()
        cur = self.cells.get(cell)
        if cur is None or cur["design"] == design or fit > cur["fitness"]:
            self.cells[cell] = {"design": design, "fitness": fit, "it": it,
                                "scores": [float(s) for s in scores]}
            return True
        return False

    def elites(self):
        return sorted(self.cells.values(), key=lambda e: -e["fitness"])

    def best(self):
        return self.elites()[0] if self.cells else None


class Evaluator:
    """Fans controller work out to a pool of single-threaded worker processes."""

    def __init__(self, cfg: TrainConfig, sim_cfg: SimConfig, ppo_cfg: PPOConfig):
        self.cfg, self.sim_cfg, self.ppo_cfg = cfg, sim_cfg, ppo_cfg
        self.model_cfg = (cfg.dim, cfg.layers)
        self.pool = ProcessPoolExecutor(cfg.workers, initializer=init_worker)

    def close(self):
        self.pool.shutdown(cancel_futures=True)

    def screen(self, state, designs, n_episodes=None, seed_base=EVAL_SEED):
        """Zero-shot deterministic scores, one array per design."""
        n = n_episodes or self.cfg.screen_episodes
        futures = [self.pool.submit(
            job_eval, state, self.model_cfg,
            [(d, self.cfg.task, seed_base + s) for s in range(n)], self.sim_cfg)
            for d in designs]
        return [f.result() for f in futures]

    def adapt(self, state, designs, seed, n_updates=None, n_episodes=None,
              seed_base=EVAL_SEED, return_state=False):
        """Fine-tune a private controller copy per design, then score it."""
        cfg = self.cfg
        eval_seeds = [seed_base + s for s in range(n_episodes or cfg.eval_episodes)]
        futures = [self.pool.submit(
            job_finetune, state, self.model_cfg, d, cfg.task,
            n_updates or cfg.inner_updates, cfg.inner_envs, seed * 1000 + i, eval_seeds,
            self.sim_cfg, self.ppo_cfg, return_state)
            for i, d in enumerate(designs)]
        return [f.result() for f in futures]

    def collect(self, state, designs, seed, rng):
        """Stochastic rollouts of `designs` (one episode each) for a PPO update."""
        chunks = [c for c in np.array_split(np.arange(len(designs)), self.cfg.workers) if len(c)]
        futures = []
        for w, chunk in enumerate(chunks):
            episodes = [(designs[i], self.cfg.task, int(rng.integers(0, EVAL_SEED)))
                        for i in chunk]
            futures.append(self.pool.submit(job_collect, state, self.model_cfg, episodes,
                                            self.sim_cfg, self.ppo_cfg, seed * 1000 + w))
        results = [f.result() for f in futures]
        return merge_batches([r[0] for r in results]), np.concatenate([r[1] for r in results])


def propose(cfg: TrainConfig, builder, archive: Archive, rng, task_id: int):
    """One batch of designs from the configured proposer."""
    if cfg.builder == "ppo":
        return sample_designs(builder, task_id, cfg.batch_designs)
    elites = archive.elites()
    if cfg.builder == "evo" and elites:
        designs = [mutate(elites[int(rng.integers(len(elites)))]["design"], rng)
                   for _ in range(cfg.batch_designs)]
    else:
        designs = [random_design(rng, require_actuator=False)
                   for _ in range(cfg.batch_designs)]
    return designs, None


def training_mix(cfg: TrainConfig, candidates, archive: Archive, rng):
    """Designs for one shared-controller update."""
    elites = [e["design"] for e in archive.elites()]
    out = []
    for _ in range(cfg.shared_episodes):
        r = rng.random()
        if candidates and r < cfg.mix_candidates:
            out.append(candidates[int(rng.integers(len(candidates)))])
        elif elites and r < cfg.mix_candidates + cfg.mix_archive:
            out.append(elites[int(rng.integers(len(elites)))])
        else:
            out.append(random_design(rng))
    return out


def train(cfg: TrainConfig) -> dict:
    assert cfg.task in TASKS and cfg.builder in ("ppo", "random", "evo")
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    log_path = out / "log.jsonl"
    log_path.write_text("")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    task_id = TASKS.index(cfg.task)
    sim_cfg, ppo_cfg, builder_cfg = SimConfig(), PPOConfig(), BuilderConfig()

    controller = Controller(cfg.dim, cfg.layers)
    ctrl_opt = torch.optim.Adam(controller.parameters(), lr=ppo_cfg.lr)
    builder = Builder()
    builder_opt = torch.optim.Adam(builder.parameters(), lr=builder_cfg.lr)
    archive = Archive()
    cache: dict = {}  # design -> (adapted fitness, iteration measured)
    ev = Evaluator(cfg, sim_cfg, ppo_cfg)
    probe_rng = np.random.default_rng(12345)
    probes = [random_design(probe_rng) for _ in range(8)]
    job_seed = cfg.seed * 100_000
    t_start = time.time()

    def shared_update(designs):
        nonlocal job_seed
        job_seed += 1
        batch, scores = ev.collect(get_state(controller), designs, job_seed, rng)
        stats = ppo_update(controller, ctrl_opt, batch, ppo_cfg)
        return float(scores.mean()), stats

    try:
        if cfg.pretrained:
            controller.load_state_dict(torch.load(cfg.pretrained))
        for u in range(0 if cfg.pretrained else cfg.pretrain_updates):
            mean, stats = shared_update([random_design(rng) for _ in range(cfg.shared_episodes)])
            if u % 5 == 0 or u == cfg.pretrain_updates - 1:
                print(f"pretrain {u:3d}  train score {mean:7.1f}  kl {stats['kl']:.3f}  "
                      f"{time.time() - t_start:6.0f}s", flush=True)
        torch.save(controller.state_dict(), out / "pretrained.pt")

        for it in range(cfg.n_outer):
            t0 = time.time()
            designs, traj = propose(cfg, builder, archive, rng, task_id)
            unique = list(dict.fromkeys(designs))
            state = get_state(controller)

            # Stage A: cheap zero-shot screening of every unique design.
            f0 = {d: fitness(s, d, cfg) for d, s in zip(unique, ev.screen(state, unique))}
            t1 = time.time()

            # Stage B: adapt the promising ones, a few random ones, and stale elites.
            fresh = {d for d in unique if d in cache and it - cache[d][1] <= cfg.cache_ttl}
            pool = sorted((d for d in unique if d not in fresh), key=lambda d: -f0[d])
            n_top = max(0, cfg.n_promote - cfg.n_explore)
            promoted = pool[:n_top]
            rest = pool[n_top:]
            if rest and cfg.n_explore:
                picks = rng.choice(len(rest), size=min(cfg.n_explore, len(rest)), replace=False)
                promoted += [rest[int(i)] for i in picks]
            stale = sorted((e for e in archive.cells.values() if e["design"] not in promoted
                            and e["design"] not in fresh), key=lambda e: e["it"])
            reeval = [e["design"] for e in stale[:cfg.n_reeval]]
            job_seed += 1
            adapted = promoted + reeval
            results = ev.adapt(state, adapted, job_seed)
            f1 = {}
            for d, res in zip(adapted, results):
                f1[d] = fitness(res["scores"], d, cfg)
                cache[d] = (f1[d], it)
                archive.consider(d, f1[d], it, res["scores"])
            t2 = time.time()

            # Unadapted designs are credited with the typical adaptation gain.
            gains = [f1[d] - f0[d] for d in promoted]
            gain = float(np.median(gains)) if gains else 0.0
            est = {d: f1[d] if d in f1 else cache[d][0] if d in fresh else f0[d] + gain
                   for d in unique}
            builder_stats = {}
            if traj is not None:
                shape = top_utilities if cfg.reward == "utility" else centered_ranks
                rewards = shape([est[d] for d in designs])
                elites = [e["design"] for e in archive.elites()[:cfg.n_imitate]]
                steps = construction_steps(elites, task_id) if elites else None
                builder_stats = update_builder(builder, builder_opt, traj, rewards,
                                               builder_cfg, steps)

            # Shared controller: generalist training on a mixture of designs.
            train_scores = [shared_update(training_mix(cfg, promoted, archive, rng))[0]
                            for _ in range(cfg.shared_updates)]
            probe = float(np.mean([s.mean() for s in ev.screen(get_state(controller), probes)]))
            t3 = time.time()

            best = archive.best()
            row = {
                "it": it, "time": time.time() - t_start,
                "batch_mean_est": float(np.mean([est[d] for d in designs])),
                "batch_best_est": float(max(est[d] for d in designs)),
                "batch_mean_parts": float(np.mean([d.n for d in designs])),
                "unique": len(unique), "adapted": len(adapted), "cached": len(fresh),
                "screen_best": float(max(f0.values())), "gain": gain,
                "adapted_best": float(max(f1.values())) if f1 else float("nan"),
                "adapted_mean": float(np.mean(list(f1.values()))) if f1 else float("nan"),
                "archive_best": best["fitness"], "archive_cells": len(archive.cells),
                "archive_best_design": repr(best["design"]),
                "probe": probe, "shared_train": float(np.mean(train_scores)),
                "builder": builder_stats,
                "secs": {"screen": t1 - t0, "adapt": t2 - t1, "shared": t3 - t2},
            }
            with log_path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"it {it:3d}  est mean {row['batch_mean_est']:6.1f} best "
                  f"{row['batch_best_est']:6.1f}  adapted best {row['adapted_best']:6.1f}  "
                  f"archive {best['fitness']:6.1f} ({len(archive.cells)} cells)  "
                  f"uniq {len(unique):2d}  probe {probe:6.1f}  "
                  f"[{t1 - t0:.0f}+{t2 - t1:.0f}+{t3 - t2:.0f}s]", flush=True)
            torch.save({"controller": controller.state_dict(), "builder": builder.state_dict(),
                        "it": it}, out / "ckpt.pt")
            with (out / "archive.pkl").open("wb") as fh:
                pickle.dump(archive.cells, fh)

        # Final report: longer adaptation and fresh seeds for the top designs.
        top = archive.elites()[:cfg.final_top]
        job_seed += 1
        results = ev.adapt(get_state(controller), [e["design"] for e in top], job_seed,
                           n_updates=cfg.final_updates, n_episodes=cfg.final_episodes,
                           seed_base=FINAL_SEED, return_state=True)
        final = []
        for e, res in zip(top, results):
            final.append({
                "design": e["design"], "repr": repr(e["design"]),
                "search_fitness": e["fitness"],
                "final_fitness": fitness(res["scores"], e["design"], cfg),
                "final_mean_score": float(res["scores"].mean()),
                "final_success": res["success"], "state": res["state"],
            })
        final.sort(key=lambda r: -r["final_fitness"])
        with (out / "final.pkl").open("wb") as fh:
            pickle.dump(final, fh)
        summary = [{k: v for k, v in r.items() if k not in ("design", "state")} for r in final]
        (out / "final.json").write_text(json.dumps(summary, indent=2))
        for r in summary:
            print(f"final {r['final_fitness']:6.1f} (score {r['final_mean_score']:6.1f}, "
                  f"success {r['final_success']:.2f})  {r['repr']}", flush=True)
        return {"final": summary, "seconds": time.time() - t_start}
    finally:
        ev.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(TrainConfig):
        parser.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    train(TrainConfig(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
