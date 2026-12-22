"""The project's history in one figure, from the first pilot run to the final code.

  python -m codesign.history --results results --out results/history.png

Top: the learned Builder's progress inside each run, phase after phase in the
order they were run: the best fitness in the archive and the mean fitness of the
proposed batch at every iteration (mean over seeds, band = lowest to highest seed).
Bottom: the final held-out fitness of each run's best body, every method, with
the best body's success rate. The task changed from `hurdle` to the harder
`course` between the endterm and the final, so fitness drops there by design.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f4f4f4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
METHOD_COLOR = {"Learned Builder": BLUE, "Random search": ORANGE, "Evolutionary search": AQUA}

# (label, task, folder globs of the learned Builder's runs) in the order they were run
PHASES = [
    ("Pilot", "hurdle", ["hurdle/pilot"]),
    ("Endterm\nBuilder v1", "hurdle", ["hurdle/ppo"]),
    ("Endterm\nBuilder v2", "hurdle", ["hurdle/ppo-v2"]),
    ("Course\nbefore the fix", "course", ["course/ppo_s*"]),
    ("Course\ncollapse fix", "course", ["course/ppo-fixed_s*"]),
    ("Course\nfinal code", "course", ["course/ppo-final_s*"]),
]
# (group label, [(method, folder glob)]) for the final-result panel
FINALS = [
    ("Pilot (hurdle)", [("Learned Builder", "hurdle/pilot", "Builder")]),
    ("Endterm (hurdle)", [("Learned Builder", "hurdle/ppo", "v1"),
                          ("Learned Builder", "hurdle/ppo-v2", "v2"),
                          ("Random search", "hurdle/random", "random"),
                          ("Evolutionary search", "hurdle/evo", "evo")]),
    ("Course: comparison", [("Learned Builder", "course/ppo_s*", "before\nthe fix"),
                            ("Learned Builder", "course/ppo-fixed_s*", "collapse\nfix"),
                            ("Random search", "course/random_s*", "random"),
                            ("Evolutionary search", "course/evo_s*", "evo")]),
    ("Course: final code", [("Learned Builder", "course/ppo-final_s*", "Builder")]),
]


def _runs(root: Path, pattern: str) -> list[Path]:
    return sorted(p for p in root.glob(pattern) if (p / "log.jsonl").exists())


def _log(run: Path) -> list[dict]:
    return [json.loads(line) for line in (run / "log.jsonl").read_text(encoding="utf-8").splitlines()]


def _final(run: Path) -> dict | None:
    f = run / "final.json"
    if not f.exists():
        return None
    data = json.loads(f.read_text(encoding="utf-8"))
    return (data["designs"] if isinstance(data, dict) else data)[0]


def draw(root: Path, out: Path, size=(15.0, 10.0), dpi: int = 130) -> Path:
    fig, (top, bot) = plt.subplots(2, 1, figsize=size, gridspec_kw={"height_ratios": [3, 2]})
    for ax in (top, bot):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=10)
        ax.yaxis.grid(True, color=GRID, lw=1)
        ax.set_axisbelow(True)

    # top: per-iteration progress of the learned Builder, phase after phase
    x0, ticks, change = 0, [], None
    for k, (label, task, globs) in enumerate(PHASES):
        runs = [r for g in globs for r in _runs(root, g)]
        if not runs:
            continue
        logs = [_log(r) for r in runs]
        n = min(len(lg) for lg in logs)
        best = np.array([[row["archive_best"] for row in lg[:n]] for lg in logs])
        mean = np.array([[row["batch_mean_est"] for row in lg[:n]] for lg in logs])
        xs = x0 + np.arange(n)
        if k % 2:
            top.axvspan(x0 - 0.5, x0 + n - 0.5, color=BAND, lw=0)
        if task == "course" and change is None:
            change = x0 - 0.5
        for arr, color in ((best, BLUE), (mean, ORANGE)):
            if len(runs) > 1:
                top.fill_between(xs, arr.min(0), arr.max(0), color=color, alpha=0.15, lw=0)
            top.plot(xs, arr.mean(0), color=color, lw=2)
        seeds = f"{len(runs)} seeds" if len(runs) > 1 else "1 seed"
        top.text(x0 + n / 2 - 0.5, 1.0, f"{label}\n{seeds}", transform=top.get_xaxis_transform(),
                 ha="center", va="bottom", fontsize=10, color=INK)
        ticks.append((x0, 0))
        x0 += n
    if change is not None:
        top.axvline(change, color=INK2, lw=1.5, ls="--")
        top.text(change + 0.8, 0.93, "task made harder:\nhurdle → course", color=INK2, fontsize=10,
                 transform=top.get_xaxis_transform(), va="top")
    top.set_xlim(-0.5, x0 - 0.5)
    top.set_xticks([t for t, _ in ticks] + [x0 - 1])
    top.set_xticklabels(["start"] * len(ticks) + [""], fontsize=9)
    top.set_ylabel("fitness", color=INK, fontsize=11)
    top.set_xlabel("outer iteration within each run (phases in the order they were run)",
                   color=INK2, fontsize=10)
    top.plot([], [], color=BLUE, lw=2, label="best fitness in the archive")
    top.plot([], [], color=ORANGE, lw=2, label="mean fitness of the proposed batch")
    top.fill_between([], [], [], color=INK2, alpha=0.15, label="lowest to highest seed")
    top.legend(loc="upper right", frameon=False, fontsize=10, labelcolor=INK)
    top.set_title("The learned Builder over the whole project", loc="left", fontsize=14,
                  color=INK, pad=48)

    # bottom: final held-out fitness of every run's best body
    pos, labels, ref_span = 0.0, [], None
    for gi, (glabel, entries) in enumerate(FINALS):
        start = pos
        for method, pattern, short in entries:
            vals = [(f["final_fitness"], f["final_success"])
                    for f in (_final(r) for r in _runs(root, pattern)) if f is not None]
            if not vals:
                continue
            fit = np.array([v for v, _ in vals])
            succ = np.mean([s for _, s in vals])
            color = METHOD_COLOR[method]
            bot.scatter(np.full(len(fit), pos), fit, s=60, color=color, edgecolor="white",
                        linewidth=1.5, zorder=3)
            if len(fit) > 1:
                bot.plot([pos - 0.25, pos + 0.25], [fit.mean()] * 2, color=INK, lw=2, zorder=4)
            bot.text(pos, fit.max() + 6, f"{succ:.0%}", ha="center", fontsize=9, color=INK2)
            bot.text(pos, 6, short, ha="center", va="bottom", fontsize=9, color=INK2)
            pos += 1
        if pos == start:
            continue
        if glabel.startswith("Course") and ref_span is None:
            ref_span = start - 0.5
        labels.append(((start + pos - 1) / 2, glabel))
        bot.axvline(pos, color=GRID, lw=1)
        pos += 1
    ref = root / "reference" / "long_car.json"
    if not ref.exists():
        ref = root / "course" / "reference" / "long_car.json"
    if ref.exists() and ref_span is not None:
        lc = np.mean([s["final_fitness"] for s in json.loads(ref.read_text())["seeds"].values()])
        bot.plot([ref_span, pos - 1.5], [lc, lc], color=INK2, ls="--", lw=1.5)
        bot.text(ref_span + 0.1, lc + 4, f"hand-built long car {lc:.0f}", ha="left", fontsize=9,
                 color=INK2)
    bot.set_xticks([x for x, _ in labels])
    bot.set_xticklabels([t for _, t in labels], fontsize=10, color=INK)
    bot.set_xlim(-0.8, pos - 1.2)
    bot.set_ylim(0, 190)
    bot.set_ylabel("final fitness\n(32 unseen seeds)", color=INK, fontsize=11)
    for method, color in METHOD_COLOR.items():
        bot.scatter([], [], s=60, color=color, label=method)
    bot.plot([], [], color=INK, lw=2, label="mean over seeds")
    bot.legend(loc="upper right", frameon=False, fontsize=10, ncol=2, labelcolor=INK)
    bot.set_title("Final result of every run (label above = success rate of the best body)",
                  loc="left", fontsize=12, color=INK)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/history.png"))
    parser.add_argument("--size", type=float, nargs=2, default=(15.0, 10.0), help="inches")
    parser.add_argument("--dpi", type=int, default=130)
    args = parser.parse_args()
    print(draw(args.results, args.out, tuple(args.size), args.dpi))


if __name__ == "__main__":
    main()
