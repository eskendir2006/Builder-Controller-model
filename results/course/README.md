# Course task: proposer comparison

`course` is a 1.0 m gap followed by a 0.62 m tunnel (see `codesign/terrain.py`).
Each method ran 20 outer iterations on seeds 0, 1 and 2, with 4 worker processes,
a held-out check every 4 iterations, and the same pre-trained controller per
seed. `ppo` is the Builder before the collapse fix; `ppo-fixed` is the fixed Builder
without the imitation term; `ppo-final` is the final code on `main`, with it
(commit a3ffad1). Each folder holds the run's `config.json`, `log.jsonl` and
`final.json` (checkpoints are not kept). Redraw with
`python -m codesign.compare plot results/course`.

![comparison](compare.png)

| Method | Seed 0 | Seed 1 | Seed 2 | Mean ± 95% CI | Success (mean) |
| --- | --- | --- | --- | --- | --- |
| ppo-final | 40.5 | 117.9 (84%) | 40.9 | 66.4 ± 110.6 | 28% |
| ppo-fixed | 39.1 | 45.5 (31%) | 77.7 (62%) | 54.1 ± 51.4 | 31% |
| random | 33.6 | 38.7 | 64.2 (53%) | 45.5 ± 40.8 | 18% |
| ppo | 42.3 | 44.9 | 38.5 | 41.9 ± 8.0 | 0% |
| evo | 34.0 | 38.1 | 42.8 | 38.3 ± 10.9 | 0% |

Final fitness of each run's best design: 24 adaptation updates, 32 seeds never
used in the search. Percentages are that design's success rate.

- The final code (`ppo-final`, with the imitation term) found the best body of
  the project on seed 1: fitness 117.9, 84% success, better than the hand-built
  long car. On seeds 0 and 2 it found no passing body.
- Without imitation, the fixed Builder is the only method that found partly succeeding bodies on
  two of three seeds, and it has the highest mean; with three seeds the
  intervals overlap, so this is not yet a significant difference.
- The old Builder and evo never succeeded; their best bodies have one or two parts.
- Every method's mean is far below the hand-built long car (chassis + 4 parts).
  Scored exactly like the final designs (24 updates from each seed's pre-trained
  controller, 32 unseen seeds), it reaches fitness 104.0 / 103.3 / 104.2 on seeds
  0 / 1 / 2, 78% success, mean score 138 (`reference/long_car.json`). The
  controller can drive a good body through the course; the search does not yet
  find one reliably.

## Other folders

| Folder | Contents |
| --- | --- |
| `agents/` | the best body of one run per method with its adapted controller, for `python -m codesign.demo play` (`ppo-final.pkl`: ppo-final seed 1, the demo's agent; `ppo.pkl`: ppo-fixed seed 2; `random.pkl`: random seed 2; `evo.pkl`: evo seed 2; `ppo-old.pkl`: ppo seed 1) |
| `demo/` | backup recordings of the demo: learned Builder (top) against evo (bottom) on demo seeds 0–4 and 5–9, in order, not picked |
| `reference/` | the hand-built long car scored with the final protocol |
