"""Live demonstration of trained agents: a designed body driven by its controller.

  python -m codesign.demo play results/course/agents/ppo.pkl --vs results/course/agents/evo.pkl
  python -m codesign.demo play results/course/agents/ppo.pkl --episodes 3 --save demo.gif
  python -m codesign.demo export runs/course_compare_fixed/ppo_s2 --label "Learned Builder" \\
      --out results/course/agents/ppo.pkl

`play` opens a window and runs each agent on the same course layouts, drawn
from seeds that were never used for training or scoring (DEMO_SEED + k). With
--vs a second agent runs beside the first on identical layouts. The panel says
how each episode ended: success means the chassis stayed in the yellow goal zone
for 25 consecutive control steps (0.5 s). --save writes a GIF instead of opening
a window, as a backup recording.

`export` copies one agent (design + adapted controller weights + its held-out
scores) out of a run's final.pkl, so the demo does not need the large run folder.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import matplotlib

DEMO_SEED = 3_000_000_000  # above every seed used for training (<1e9), search eval and scoring


def export(run: Path, rank: int, label: str, out: Path) -> Path:
    cfg = json.loads((run / "config.json").read_text())
    entry = pickle.loads((run / "final.pkl").read_bytes())[rank]
    agent = {"label": label, "task": cfg["task"], "dim": cfg["dim"], "layers": cfg["layers"],
             "design": entry["design"], "state": entry["state"],
             "final_fitness": entry["final_fitness"], "final_success": entry["final_success"],
             "source": f"{run.name} rank {rank}"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps(agent))
    return out


def _outcome(sim) -> str:
    if sim.success:
        return f"SUCCESS in {sim.t / 50:.1f} s"
    if sim.exploded:
        return "physics blew up"
    if sim.chassis.position.y < -0.3:
        return "fell into the gap"
    return "ran out of time"


def episodes(agents, n_episodes: int, first: int, speed: int, hold: int):
    """Precompute every frame: one snapshot per agent plus status lines."""
    import torch

    from .models import Controller, set_state
    from .sim import Sim

    models = []
    for a in agents:
        m = Controller(a["dim"], a["layers"])
        set_state(m, a["state"])
        d = a["design"]
        models.append((m, torch.from_numpy(d.node_mask())[None],
                       torch.from_numpy(d.tree_dist())[None],
                       torch.from_numpy(d.act_mask())[None]))
    wins = [0] * len(agents)
    frames = []
    for k in range(n_episodes):
        seed = DEMO_SEED + first + k
        sims = [Sim(a["design"], a["task"], seed) for a in agents]
        while True:
            for sim, (m, mask, dist, act_mask) in zip(sims, models):
                for _ in range(speed):
                    if sim.done:
                        break
                    obs = torch.from_numpy(sim.obs())[None]
                    action, _, _ = m.act(obs, mask, dist, act_mask, deterministic=True)
                    sim.step(action[0].numpy())
            all_done = all(s.done for s in sims)
            if all_done:
                wins = [w + s.success for w, s in zip(wins, sims)]
            status = []
            for i, sim in enumerate(sims):
                state = _outcome(sim) if sim.done else f"t = {sim.t / 50:4.1f} s"
                status.append(f"episode {k + 1}/{n_episodes} (seed {first + k})   {state}   "
                              f"distance to goal {sim.d:4.1f} m   "
                              f"successes {wins[i]}/{k + int(all_done)}")
            frames.append(([s.snapshot() for s in sims], status,
                           [s.success if s.done else None for s in sims]))
            if all_done:
                frames.extend([frames[-1]] * hold)
                break
    return frames, wins


def play(paths, n_episodes: int, first: int, save: Path | None, speed: int, fps: int):
    if save is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    from .render import draw

    agents = [pickle.loads(Path(p).read_bytes()) for p in paths]
    frames, wins = episodes(agents, n_episodes, first, speed, hold=fps * 3 // 2)
    fig, axes = plt.subplots(len(agents), 1, figsize=(11, 2.6 * len(agents) + 0.4),
                             squeeze=False)
    axes = axes[:, 0]

    def show(frame):
        snaps, status, result = frame
        for ax, a, snap, line, res in zip(axes, agents, snaps, status, result):
            ax.clear()
            draw(ax, snap)
            ax.set_xlim(-1.5, snap["goal"][0] + 2.0)
            ax.set_ylim(-1.2, 2.4)
            ax.set_title(f"{a['label']}: chassis + {a['design'].n - 1} parts, held-out fitness "
                         f"{a['final_fitness']:.0f}, success {a['final_success']:.0%} "
                         f"on 32 unseen seeds", fontsize=10, loc="left")
            color = "black" if res is None else ("#2e7d32" if res else "#c62828")
            ax.text(0.01, 0.04, line, transform=ax.transAxes, fontsize=9, color=color,
                    family="monospace", bbox=dict(facecolor="white", alpha=0.8, lw=0))
        return []

    fig.tight_layout()
    anim = FuncAnimation(fig, show, frames=frames, interval=1000 / fps, repeat=False,
                         blit=False, cache_frame_data=False)
    if save is not None:
        anim.save(save, writer=PillowWriter(fps=fps), dpi=70)
        plt.close(fig)
    else:
        plt.show()
    for a, w in zip(agents, wins):
        print(f"{a['label']}: {w}/{n_episodes} successes")
    return wins


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play")
    p.add_argument("agent", type=Path)
    p.add_argument("--vs", type=Path, help="a second agent, shown below on the same layouts")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--first", type=int, default=0, help="offset of the first demo seed")
    p.add_argument("--speed", type=int, default=2, help="control steps per frame (2 = real time)")
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--save", type=Path, help="write a GIF instead of opening a window")
    e = sub.add_parser("export")
    e.add_argument("run", type=Path)
    e.add_argument("--rank", type=int, default=0)
    e.add_argument("--label", required=True)
    e.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "export":
        print(export(args.run, args.rank, args.label, args.out))
    else:
        play([args.agent] + ([args.vs] if args.vs else []), args.episodes, args.first,
             args.save, args.speed, args.fps)


if __name__ == "__main__":
    main()
