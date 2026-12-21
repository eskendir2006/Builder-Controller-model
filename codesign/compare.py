"""Compare design proposers over several seeds at equal simulation budget.

  python -m codesign.compare run --task course --methods ppo random evo --seeds 0 1 2 \\
      --out runs/course --max_env_steps 20000000
  python -m codesign.compare plot runs/course

`run` trains every method x seed into OUT/<method>_s<seed>, skipping runs that
already finished, so an interrupted grid can be restarted with the same command.
Every other TrainConfig field can be passed as a flag and applies to all runs.

`plot` draws held-out fitness (top archive designs adapted and scored on seeds
the search never sees) against simulated steps, as mean and 95% interval over
seeds, and writes OUT/compare.png and OUT/summary.md.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

import numpy as np

# 97.5% quantiles of Student's t by degrees of freedom.
_T975 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26,
         10: 2.23, 15: 2.13, 20: 2.09, 30: 2.04}


def t975(df: int) -> float:
    if df <= 0:
        return float("nan")
    for k in sorted(_T975):
        if df <= k:
            return _T975[k]
    return 1.96


def mean_ci(values) -> tuple[float, float]:
    """Mean and half-width of the 95% t-interval."""
    v = np.asarray(values, dtype=np.float64)
    if len(v) < 2:
        return float(v.mean()) if len(v) else float("nan"), float("nan")
    return float(v.mean()), float(t975(len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def run_grid(args, extra: dict) -> None:
    from .train import TrainConfig, train
    out = Path(args.out)
    for seed in args.seeds:
        for method in args.methods:
            run_dir = out / f"{method}_s{seed}"
            if (run_dir / "final.json").exists():
                print(f"skip {run_dir} (finished)", flush=True)
                continue
            # Every method of one seed starts from the same pre-trained controller.
            shared = [out / f"{m}_s{seed}" / "pretrained.pt" for m in args.methods]
            ready = [str(p) for p in shared if p.exists()]
            opts = dict(extra)
            if ready and not opts.get("pretrained"):
                opts["pretrained"] = ready[0]
            print(f"=== {run_dir}" + (f" (controller from {ready[0]})" if ready else ""),
                  flush=True)
            train(TrainConfig(task=args.task, builder=method, seed=seed, out=str(run_dir),
                              **opts))


def load_runs(root: Path) -> dict:
    """{method: [run, ...]} for every finished or partial run under `root`."""
    groups: dict = {}
    for log in sorted(root.glob("*/log.jsonl")):
        method = log.parent.name.rsplit("_s", 1)[0]
        rows = [json.loads(line) for line in log.read_text().splitlines() if line]
        hold = [r for r in rows if "holdout_best" in r]
        final = None
        if (log.parent / "final.json").exists():
            final = json.loads((log.parent / "final.json").read_text())
        groups.setdefault(method, []).append({"name": log.parent.name, "rows": rows,
                                              "holdout": hold, "final": final})
    return groups


def summarize(groups: dict) -> str:
    lines = ["| Method | Runs | Final fitness (mean ± 95% CI) | Final success | "
             "Best design's parts | Search steps (M) |",
             "| --- | --- | --- | --- | --- | --- |"]
    for method, runs in sorted(groups.items()):
        done = [r for r in runs if r["final"]]
        if not done:
            lines.append(f"| {method} | 0 of {len(runs)} finished | | | | |")
            continue
        best = [r["final"]["designs"][0] for r in done]
        fit, fit_ci = mean_ci([b["final_fitness"] for b in best])
        succ, _ = mean_ci([b["final_success"] for b in best])
        parts = np.mean([b["repr"].count("@") for b in best])
        steps = np.mean([r["final"]["env_steps"] for r in done]) / 1e6
        lines.append(f"| {method} | {len(done)} | {fit:.1f} ± {fit_ci:.1f} | {succ:.0%} | "
                     f"{parts:.1f} | {steps:.1f} |")
    return "\n".join(lines)


def plot(root: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = load_runs(root)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    for method, runs in sorted(groups.items()):
        curves = [r["holdout"] for r in runs if r["holdout"]]
        if not curves:
            continue
        lo = max(c[0]["env_steps"] for c in curves)
        hi = min(c[-1]["env_steps"] for c in curves)
        if hi <= lo:  # a single checkpoint each: plot the points
            xs = [c[-1]["env_steps"] / 1e6 for c in curves]
            ax.plot(xs, [c[-1]["holdout_best"] for c in curves], "o", label=method)
            continue
        grid = np.linspace(lo, hi, 50)
        ys = np.array([np.interp(grid, [p["env_steps"] for p in c],
                                 [p["holdout_best"] for p in c]) for c in curves])
        stats = [mean_ci(col) for col in ys.T]
        mean = np.array([m for m, _ in stats])
        half = np.nan_to_num(np.array([h for _, h in stats]))
        line, = ax.plot(grid / 1e6, mean, lw=2, label=f"{method} (n={len(curves)})")
        ax.fill_between(grid / 1e6, mean - half, mean + half, color=line.get_color(), alpha=0.2)
    ax.set_xlabel("simulated control steps (millions)")
    ax.set_ylabel("held-out fitness of best design")
    ax.set_title("Search progress, mean and 95% interval over seeds", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    methods = sorted(groups)
    for k, method in enumerate(methods):
        vals = [r["final"]["designs"][0]["final_fitness"] for r in groups[method] if r["final"]]
        if not vals:
            continue
        ax.plot([k] * len(vals), vals, "o", color="0.6", ms=5)
        m, h = mean_ci(vals)
        ax.errorbar([k], [m], yerr=[[0 if np.isnan(h) else h]], fmt="s", color="black",
                    capsize=6, ms=7)
    ax.set_xticks(range(len(methods)), methods)
    ax.set_ylabel("final fitness (32 unseen seeds)")
    ax.set_title("Best design at the end of each run", fontsize=10)
    ax.grid(alpha=0.3, axis="y")
    fig.suptitle(f"{root.name}", fontsize=12)
    fig.tight_layout()
    out = root / "compare.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    (root / "summary.md").write_text(summarize(groups) + "\n", encoding="utf-8")
    return out


def main():
    from .train import TrainConfig, add_config_args
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--task", default="course")
    run.add_argument("--methods", nargs="+", default=["ppo", "random", "evo"])
    run.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    run.add_argument("--out", default="runs/compare")
    add_config_args(run, skip=("task", "builder", "seed", "out"))
    show = sub.add_parser("plot")
    show.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.cmd == "run":
        names = {f.name for f in fields(TrainConfig)}
        extra = {k: v for k, v in vars(args).items()
                 if k in names and k not in ("task", "builder", "seed", "out")}
        run_grid(args, extra)
        print(plot(Path(args.out)))
        print(summarize(load_runs(Path(args.out))))
    else:
        print(plot(args.root))
        print(summarize(load_runs(args.root)))


if __name__ == "__main__":
    main()
