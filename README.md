# codesign

Reinforcement learning that designs a 2D robot's body and its controller together.
A Builder policy assembles robots from a chassis, wheels, beams, motor limbs and
spring limbs; a shared Controller policy drives them in a Pymunk simulation.
See [DESIGN.md](DESIGN.md) for the design and how it differs from the original spec,
and [REPORT.md](REPORT.md) for the first experiment's results and recommended next steps.

## Setup

```
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
```

## Run

```
.venv\Scripts\python -m pytest                       # about 2 minutes
.venv\Scripts\python -m codesign.train --task hurdle --builder ppo --out runs/hurdle_ppo
.venv\Scripts\python -m codesign.train --task hurdle --builder random --out runs/hurdle_random
.venv\Scripts\python -m codesign.train --task hurdle --builder evo --out runs/hurdle_evo
```

Tasks are `locomote`, `push` and `hurdle`. Every field of `TrainConfig` in
`codesign/train.py` is a command-line flag. With the defaults on a 16-core CPU an
outer iteration takes about two minutes.

Each run writes `log.jsonl` (one row per iteration), `archive.pkl` (best design per
cell), `ckpt.pt`, and at the end `final.json` / `final.pkl` (top designs re-scored on
unseen seeds, with their adapted controllers).

## Look at results

```
.venv\Scripts\python -m codesign.render gallery runs/hurdle_ppo
.venv\Scripts\python -m codesign.render curves runs/hurdle_ppo runs/hurdle_random runs/hurdle_evo --out runs/curves.png
.venv\Scripts\python -m codesign.render replay runs/hurdle_ppo --rank 0
```

## Layout

| File | Contents |
|---|---|
| `codesign/morph.py` | design trees, part geometry, legality mask, random designs, mutation |
| `codesign/sim.py` | Pymunk world, tasks, observations, rewards, score |
| `codesign/models.py` | graph transformer encoder, Controller, autoregressive Builder |
| `codesign/ppo.py` | rollouts, Controller PPO, worker jobs |
| `codesign/builder.py` | design sampling and Builder PPO |
| `codesign/train.py` | the bilevel loop, archive, baselines |
| `codesign/render.py` | gallery, learning curves, replay GIF |
