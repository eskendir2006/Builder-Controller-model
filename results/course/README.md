# Course task: proposer comparison

`course` is a 1.0 m gap followed by a 0.62 m tunnel (see `codesign/terrain.py`).
Each method ran 20 outer iterations on seeds 0, 1 and 2, with 4 worker processes,
a held-out check every 4 iterations, and the same pre-trained controller per
seed. `ppo` is the Builder before the collapse fix; `ppo-fixed` is the Builder on
this branch. Each folder holds the run's `config.json`, `log.jsonl` and
`final.json` (checkpoints are not kept). Redraw with
`python -m codesign.compare plot results/course`.

![comparison](compare.png)

| Method | Seed 0 | Seed 1 | Seed 2 | Mean ± 95% CI | Success (mean) |
| --- | --- | --- | --- | --- | --- |
| ppo-fixed | 39.1 | 45.5 (31%) | 77.7 (62%) | 54.1 ± 51.4 | 31% |
| random | 33.6 | 38.7 | 64.2 (53%) | 45.5 ± 40.8 | 18% |
| ppo | 42.3 | 44.9 | 38.5 | 41.9 ± 8.0 | 0% |
| evo | 34.0 | 38.1 | 42.8 | 38.3 ± 10.9 | 0% |

Final fitness of each run's best design: 24 adaptation updates, 32 seeds never
used in the search. Percentages are that design's success rate.

- The fixed Builder is the only method that found partly succeeding bodies on
  two of three seeds, and it has the highest mean; with three seeds the
  intervals overlap, so this is not yet a significant difference.
- The old Builder and evo never succeeded; their best bodies have one or two parts.
- Every method is far below the hand-built five-part long car, which reaches a
  mean score of 122.7 and 69% success after the same 8-update adaptation. The
  controller can drive a good body through the course; the search does not yet
  find one reliably.
