# codesign: learning a robot's body and its controller together

A **Builder** policy assembles a 2D robot from a chassis, wheels, beams, motor
limbs and spring limbs; a **Controller** policy drives whatever body it is given
through a Pymunk physics simulation. Both are trained with PPO. The headline task,
`course`, is a gap followed by a low tunnel: big wheels cross the gap but do not
fit under the tunnel, so the body has to be designed.

| Read | For |
| --- | --- |
| [FINAL_REPORT.md](FINAL_REPORT.md) | the final report: problem, MDPs, algorithm, results, limitations, AI use, contributions |
| [DEFENSE.md](DEFENSE.md) | demo runbook and likely questions |
| [DESIGN.md](DESIGN.md) | full design notes and every experiment's findings |
| [REPORT.md](REPORT.md) | the endterm report (hurdle task) |
| [results/course](results/course) | saved results: logs, final scores, plot, trained agents, demo recordings |
| [results/history.png](results/history.png) | every run of the project, from the first pilot to the final code (`python -m codesign.history`) |
| [results/hurdle](results/hurdle), [results/distill](results/distill) | logs of the endterm hurdle runs and of the distillation check |

## Setup

Python 3.12, CPU only.

```
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
```

On macOS or Linux use `.venv/bin/python` instead of `.venv\Scripts\python` in
every command.

## Demo: watch a trained agent

```
.venv\Scripts\python -m codesign.demo play results/course/agents/ppo-final.pkl --vs results/course/agents/evo.pkl
```

A window shows the learned agent (top) and the best body evolutionary search
found (bottom) on the same course layouts, from seeds never used for training or
scoring. An episode succeeds when the chassis stays in the yellow goal zone for
0.5 s; the text under each panel says how each episode ended and keeps a
success count. Useful options: `--episodes 5`, `--first 5` (start at demo seed
5), `--speed 4` (faster), `--save demo.gif` (record instead of showing). Other
agents in `results/course/agents`: `ppo.pkl` (fixed Builder without imitation),
`random.pkl` (best of random search) and `ppo-old.pkl` (Builder before the
collapse fix).

Backup recordings: `results/course/demo/demo_seeds_0-4.gif` and
`demo_seeds_5-9.gif`, the first ten demo seeds in order (not picked). The
learned agent's success rate on 32 held-out seeds is 84%.

## Tests

```
.venv\Scripts\python -m pytest          # 45 tests, about 5 minutes
```

## Reproduce the results

The comparison in the report (3 methods x 3 seeds, 20 iterations each; about 2
hours per run with 4 workers, runs can go in parallel if memory allows):

```
.venv\Scripts\python -m codesign.compare run --task course --seeds 0 1 2 --out runs/course --workers 4 --n_outer 20 --holdout_every 4
.venv\Scripts\python -m codesign.compare plot runs/course
```

`compare run` trains every method on every seed from a shared pre-trained
controller per seed, skips runs that already finished, and `compare plot` writes
`compare.png` and `summary.md` (mean and 95% interval over seeds). To redraw the
saved results: `python -m codesign.compare plot results/course`.

One training run, any task (`locomote`, `push`, `hurdle`, `gap`, `tunnel`,
`stairs`, `course`) and proposer (`ppo`, `random`, `evo`):

```
.venv\Scripts\python -m codesign.train --task course --builder ppo --seed 0 --out runs/course_ppo
```

Every field of `TrainConfig` in `codesign/train.py` is a flag; booleans take
`true` / `false`. A run writes `config.json`, `log.jsonl` (one row per iteration,
with simulated steps and periodic held-out scores), `archive.pkl`, `ckpt.pt`,
and at the end `final.json` / `final.pkl` (top bodies re-scored on 32 unseen
seeds, with their adapted controllers).

Other tools:

```
.venv\Scripts\python -m codesign.calibrate --tasks gap tunnel course   # does a task need design?
.venv\Scripts\python -m codesign.render gallery runs/course_ppo         # best body per archive cell
.venv\Scripts\python -m codesign.render replay runs/course_ppo --rank 0 # GIF of a final body
```

## Code

| File | Contents |
|---|---|
| `codesign/morph.py` | design trees, part geometry, legality mask, random designs, mutation |
| `codesign/terrain.py` | floor, pit and ceiling layout of each task |
| `codesign/sim.py` | Pymunk world, observations, rewards, termination, score |
| `codesign/models.py` | graph transformer encoder, Controller, autoregressive Builder |
| `codesign/ppo.py` | rollouts, Controller PPO, distillation, worker jobs |
| `codesign/builder.py` | design sampling and Builder PPO |
| `codesign/train.py` | the bilevel loop, archive, baselines |
| `codesign/compare.py` | methods x seeds grid, plots with confidence intervals |
| `codesign/calibrate.py` | hand-built vs random bodies under a scripted controller |
| `codesign/demo.py` | live demo and agent export |
| `codesign/history.py` | the project-history figure |
| `codesign/render.py` | gallery, learning curves, replay GIF |
