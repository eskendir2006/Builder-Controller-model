"""Pictures of a training run.

  python -m codesign.render gallery runs/hurdle_ppo
  python -m codesign.render curves runs/hurdle_ppo runs/hurdle_random --out curves.png
  python -m codesign.render replay runs/hurdle_ppo --rank 0
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import matplotlib

if "matplotlib.pyplot" not in sys.modules:  # the live demo picks its own backend first
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402

from .models import Controller, set_state  # noqa: E402
from .morph import (BEAM_MOTOR, BEAM_WELD, CHASSIS, SPRING_SOFT, SPRING_STIFF,  # noqa: E402
                    WHEEL)
from .sim import Sim  # noqa: E402
from .train import FINAL_SEED  # noqa: E402

COLORS = {CHASSIS: "#4c566a", WHEEL: "#2e3440", BEAM_WELD: "#8f9bb3",
          BEAM_MOTOR: "#d08770", SPRING_SOFT: "#a3be8c", SPRING_STIFF: "#5e8f5a"}
LABELS = {CHASSIS: "chassis", WHEEL: "driven wheel", BEAM_WELD: "welded beam",
          BEAM_MOTOR: "motor limb", SPRING_SOFT: "soft spring limb",
          SPRING_STIFF: "stiff spring limb"}


def draw(ax, snap: dict, world: bool = True):
    """Draw one simulation snapshot."""
    if world:
        for x0, y0, x1, y1 in snap["terrain"]:
            color = "#e5e9f0" if y0 < 0 and y1 <= 0 else "#b0b7c3"
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color=color, zorder=1))
        gx, zone = snap["goal"]
        ax.add_patch(Rectangle((gx - zone, 0), 2 * zone, 0.06, color="#ebcb8b", zorder=2))
        if "block" in snap:
            ax.add_patch(Polygon(snap["block"], color="#bf616a", zorder=2))
    for part in snap["parts"]:
        color = COLORS[part["kind"]]
        if "circle" in part:
            x, y, r = part["circle"]
            ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor="white", lw=0.8, zorder=4))
            a = part["angle"]
            ax.plot([x, x + r * np.cos(a)], [y, y + r * np.sin(a)], color="white", lw=1, zorder=5)
        else:
            ax.add_patch(Polygon(part["poly"], facecolor=color, edgecolor="white", lw=0.8,
                                 zorder=3))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def gallery(run: Path, top: int = 12, out: Path | None = None):
    cfg = json.loads((run / "config.json").read_text())
    cells = pickle.loads((run / "archive.pkl").read_bytes())
    elites = sorted(cells.values(), key=lambda e: -e["fitness"])[:top]
    cols = 4
    rows = (len(elites) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, elite in zip(axes.flat, elites):
        ax.axis("on")
        sim = Sim(elite["design"], cfg["task"], seed=0)
        draw(ax, sim.snapshot(), world=False)
        cx, cy = sim.chassis.position
        ax.axhspan(-1, 0, color="#e5e9f0", zorder=0)
        ax.set_xlim(cx - 1.9, cx + 1.9)
        ax.set_ylim(-0.15, cy + 1.6)
        ax.set_title(f"fitness {elite['fitness']:.0f}", fontsize=10)
    handles = [plt.Line2D([], [], marker="s", ls="", color=COLORS[k], label=LABELS[k])
               for k in COLORS]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=9)
    fig.suptitle(f"{run.name}: best design per archive cell ({cfg['task']})", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    out = out or run / "gallery.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def curves(runs: list[Path], out: Path):
    panels = [("archive_best", "best fitness in archive"),
              ("batch_mean_est", "mean fitness of proposed designs"),
              ("archive_cells", "archive cells filled"),
              ("probe", "shared controller, zero-shot on fixed probes")]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.6))
    for run in runs:
        rows = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
        its = [r["it"] for r in rows]
        for ax, (key, _) in zip(axes, panels):
            ax.plot(its, [r[key] for r in rows], label=run.name, lw=1.8)
    for ax, (_, title) in zip(axes, panels):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("outer iteration")
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def replay(run: Path, rank: int = 0, seed: int = FINAL_SEED, out: Path | None = None):
    cfg = json.loads((run / "config.json").read_text())
    entry = pickle.loads((run / "final.pkl").read_bytes())[rank]
    model = Controller(cfg["dim"], cfg["layers"])
    set_state(model, entry["state"])
    design = entry["design"]
    sim = Sim(design, cfg["task"], seed)
    mask = torch.from_numpy(design.node_mask())[None]
    dist = torch.from_numpy(design.tree_dist())[None]
    act_mask = torch.from_numpy(design.act_mask())[None]
    frames = [sim.snapshot()]
    while not sim.done:
        action, _, _ = model.act(torch.from_numpy(sim.obs())[None], mask, dist, act_mask, True)
        sim.step(action[0].numpy())
        if sim.t % 2 == 0 or sim.done:
            frames.append(sim.snapshot())

    fig, ax = plt.subplots(figsize=(11, 2.6))

    def show(snap):
        ax.clear()
        draw(ax, snap)
        ax.set_xlim(-1.5, snap["goal"][0] + 2.0)
        ax.set_ylim(-1.1, 2.6)
        ax.set_title(f"{run.name} rank {rank}: {cfg['task']}, t = {snap['t'] / 50:.1f}s",
                     fontsize=10)

    anim = FuncAnimation(fig, show, frames=frames, interval=40)
    out = out or run / f"replay_{rank}.gif"
    anim.save(out, writer=PillowWriter(fps=25))
    plt.close(fig)
    return out, sim.score, sim.success


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["gallery", "curves", "replay"])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()
    if args.what == "gallery":
        print(gallery(args.runs[0], out=args.out))
    elif args.what == "curves":
        print(curves(args.runs, args.out or args.runs[0] / "curves.png"))
    else:
        print(*replay(args.runs[0], args.rank, out=args.out))


if __name__ == "__main__":
    main()
