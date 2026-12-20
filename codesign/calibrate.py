"""Check that a task needs design, before spending hours of training on it.

Scores hand-built bodies and many random bodies on each task with a scripted
controller: wheels drive towards the goal and brake in the zone, limbs hold
still or swing. A task is useful when some hand-built body succeeds but few
random bodies do.

  python -m codesign.calibrate --tasks hurdle gap tunnel stairs --random 300
"""
from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .morph import BEAM_MOTOR, BEAM_WELD, N_MAX, SPRING_STIFF, WHEEL, Design, random_design
from .sim import TASKS, Sim

FRONT, REAR, TOP, BOTTOM, BOTTOM_FRONT, BOTTOM_REAR = range(6)
TIP = 0


def hand_designs() -> dict:
    """Named bodies a person might build, from simplest to most elaborate."""
    d = {}
    d["small car"] = Design().add(0, BOTTOM_FRONT, WHEEL, 0).add(0, BOTTOM_REAR, WHEEL, 0)
    d["flat car"] = Design().add(0, FRONT, WHEEL, 0).add(0, REAR, WHEEL, 0)
    d["mid car"] = Design().add(0, FRONT, WHEEL, 1).add(0, REAR, WHEEL, 1)
    d["big car"] = Design().add(0, FRONT, WHEEL, 2).add(0, REAR, WHEEL, 2)
    d["big front"] = Design().add(0, FRONT, WHEEL, 2).add(0, REAR, WHEEL, 1)
    long = (Design().add(0, FRONT, BEAM_WELD, 2).add(1, TIP, WHEEL, 1)
            .add(0, REAR, BEAM_WELD, 2).add(3, TIP, WHEEL, 1))
    d["long car"] = long
    d["long car + mid wheels"] = long.add(0, BOTTOM_FRONT, WHEEL, 0).add(0, BOTTOM_REAR, WHEEL, 0)
    d["long flat car"] = (Design().add(0, FRONT, BEAM_WELD, 1).add(1, TIP, WHEEL, 0)
                          .add(0, REAR, BEAM_WELD, 1).add(3, TIP, WHEEL, 0)
                          .add(0, BOTTOM_FRONT, WHEEL, 0).add(0, BOTTOM_REAR, WHEEL, 0))
    d["big car + sprung tail"] = d["big front"].add(0, TOP, SPRING_STIFF, 1)
    d["legged"] = (Design().add(0, BOTTOM_FRONT, BEAM_MOTOR, 1).add(0, BOTTOM_REAR, BEAM_MOTOR, 1))
    return d


def scripted(sim: Sim) -> np.ndarray:
    """Wheels seek the goal; motor limbs swing in alternation."""
    design = sim.design
    err = sim.goal_x - sim.chassis.position.x
    u = np.zeros(N_MAX, dtype=np.float32)
    for i, k in enumerate(design.kind):
        if k == WHEEL:
            u[i] = -float(np.clip(1.5 * err, -1.0, 1.0))  # clockwise drives to +x
        elif k == BEAM_MOTOR:
            u[i] = math.sin(sim.t * 0.25 + i * math.pi)
    return u


def score(job):
    design, task, seed = job
    sim = Sim(design, task, seed)
    while not sim.done:
        sim.step(scripted(sim))
    return sim.score, sim.success


def run(designs, tasks, seeds, pool):
    jobs = [(d, t, s) for d in designs for t in tasks for s in range(seeds)]
    out = list(pool.map(score, jobs, chunksize=8))
    res = {}
    for (d, t, _), (sc, ok) in zip(jobs, out):
        res.setdefault((d, t), []).append((sc, ok))
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", nargs="+", default=list(TASKS))
    parser.add_argument("--random", type=int, default=300)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    hand = hand_designs()
    rng = np.random.default_rng(0)
    rand = [random_design(rng) for _ in range(args.random)]
    with ProcessPoolExecutor(args.workers) as pool:
        h = run(list(hand.values()), args.tasks, args.seeds, pool)
        r = run(rand, args.tasks, args.seeds, pool)

    print(f"{'design':24s}" + "".join(f"{t:>16s}" for t in args.tasks))
    for name, d in hand.items():
        cells = []
        for t in args.tasks:
            sc = [s for s, _ in h[(d, t)]]
            ok = np.mean([o for _, o in h[(d, t)]])
            cells.append(f"{np.mean(sc):7.0f} ({ok:4.0%})")
        print(f"{name:24s}" + "".join(f"{c:>16s}" for c in cells))
    print()
    for t in args.tasks:
        per = [(np.mean([s for s, _ in r[(d, t)]]), np.mean([o for _, o in r[(d, t)]]))
               for d in rand]
        sc = np.array([p[0] for p in per])
        ok = np.array([p[1] for p in per])
        print(f"random on {t:9s}: mean score {sc.mean():6.1f}, "
              f"bodies that always succeed {np.mean(ok == 1):5.1%}, "
              f"ever succeed {np.mean(ok > 0):5.1%}, best mean score {sc.max():6.1f}")


if __name__ == "__main__":
    main()
