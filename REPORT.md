# Co-design of robot body and controller: first results and next steps

December 2026

## Conclusion

The system works end to end, but the first experiment does not show that a learned
Builder is better than simple search. On the hurdle task every method, including
random search, found the same body (a large driven front wheel plus a second driven
wheel) and the differences between their best designs are smaller than the noise from
controller training. The task is too easy to tell the methods apart.

Three things were established:

1. **The pipeline is sound.** Designs are built legally, simulated stably, adapted in
   parallel and scored on unseen seeds; the best designs clear the hurdle 100% of the
   time on 32 held-out seeds.
2. **The original Builder update collapses, and the fix addresses that.** With plain
   rank rewards the Builder settled on a body that cannot clear the hurdle. With
   top-heavy rewards and imitation of the archive's best designs, it proposes
   hurdle-clearing bodies about 70% of the time.
3. **The shared Controller is not a generalist.** Its zero-shot score on fixed random
   designs never improved, so the cheap screening stage is weak.

The recommended next step is to make the benchmark harder and the measurements less
noisy before changing the learning method further.

## What was run

Four runs on the `hurdle` task: drive 10 m and stop in the goal zone, with a 0.45 m
step at 4 m. Each run is 30 outer iterations of 48 proposed designs, from the same
pre-trained Controller, on 6 worker processes (about 75 to 90 minutes each on a
16-core, 16 GB machine). One seed per method.

| Run | How designs are proposed |
|---|---|
| Builder v1 | Learned Builder, PPO on plain rank rewards |
| Builder v2 | Learned Builder, top-heavy rank rewards plus imitation of the six best archive designs |
| Evolutionary | Mutate a random archive elite |
| Random | Uniformly random legal designs |

All four share the same evaluation: zero-shot screening of every design, then
adaptation of 12 designs and 2 archive elites on private Controller copies, scored on
8 fixed seeds. Fitness is mean score − 0.5 × standard deviation − 2 per part, where
score is in [−100, 200]. At the end the five best archive designs are adapted for 24
updates and scored on 32 seeds never used in the search ("final fitness").

## Results

| Run | Final fitness, best design | Success | Mean fitness of proposals, last 5 iterations | Unique designs per batch, last 5 | Archive cells filled |
|---|---|---|---|---|---|
| Builder v1 | 162.0 | 100% | 30 | 11 | 50 |
| Builder v2 | 153.5 | 100% | 111 | 20 | 60 |
| Evolutionary | 164.4 | 100% | 56 | 47 | 81 |
| Random | 163.0 | 100% | 2 | 48 | 73 |

![Learning curves](report/figures/curves.png)

Best design of each run:

| Run | Best design |
|---|---|
| Builder v1 | mid wheel at the rear-bottom corner, large wheel at the front |
| Builder v2 | large front wheel, long stiff spring limb at the rear carrying a small wheel, small wheel at the rear-bottom corner |
| Evolutionary | large front wheel, mid rear wheel |
| Random | mid wheel at the rear-bottom corner, large wheel at the front |

Replays of the best designs: [evolutionary](report/figures/replay_evo_best.gif),
[Builder v2](report/figures/replay_builder_fixed_best.gif). Galleries of the best
design per archive cell:
[Builder v1](report/figures/gallery_hurdle_ppo.png),
[Builder v2](report/figures/gallery_hurdle_ppo_v2.png),
[evolutionary](report/figures/gallery_hurdle_evo.png),
[random](report/figures/gallery_hurdle_random.png).

### The task does not separate the methods

Three of the four runs already had a design above fitness 150 in their very first
batch of 48, before any learning; Builder v1 found one at iteration 3. The design
space (at most 8 parts, 4 part types, 3 sizes) is small enough, and the solution
common enough, that sampling finds it immediately. After that, every run's best
fitness sits between 158 and 164.

### Best-design differences are noise

The identical body (large front wheel, mid rear wheel) received a final fitness of
164.4 in the evolutionary run and 146.6 in the Builder v2 run. The only difference is
which Controller copy was adapted and how that adaptation went. An 18-point spread
for one design is larger than the 11-point spread between the four methods' best
designs, so the "best design" column cannot rank the methods.

### Builder v1 collapsed onto a body that fails

By the end, Builder v1 proposed a single mid wheel under the chassis 75% of the time.
That body scores 32: it reaches the hurdle and stops. It never proposed any of the six
archive designs scoring above 145. Two causes:

- Plain rank rewards treat the step from fitness 0 to 32 like the step from 32 to 160.
  When most of a batch scores near zero, a reliable 32 collects almost as much reward
  as a rare 160 and far more often.
- Nothing connected the Builder to the archive, so good designs found by exploration
  were not reinforced unless the Builder happened to sample them again.

### Builder v2 fixed the collapse, at some cost in diversity

Builder v2 raised the mean fitness of its proposals to 111, double the evolutionary
baseline's, and samples two-wheel hurdle-clearing bodies about 70% of the time. It
filled 60 archive cells against 81 for evolution and 73 for random, so it explores
less. Its best final fitness (153.5) is the lowest of the four, but given the noise
above this is not evidence that it is worse.

Two caveats: v2 changed two things at once, so the run does not say which mattered;
and with imitation the Builder partly follows the archive rather than discovering
designs itself.

### The shared Controller did not generalise

The shared Controller's zero-shot score on eight fixed random designs stayed between
4.5 and 14 in all four runs, with no upward trend. The median gain from adapting a
promoted design averaged below 1 point per iteration in every run. Together these say that for a typical
design neither the shared Controller nor eight updates of adaptation produces useful
behaviour; the high scores come from the few bodies that are easy to drive.

### Cost

An outer iteration took 148 to 180 s on average: roughly 5 s screening, 100 s
adaptation, 53 s shared-Controller training. A first attempt with 14 workers was stopped by the system
for lack of memory; 6 workers ran reliably with about 6.5 GB free.

## Limitations

- One seed per method. No confidence intervals.
- One task. Nothing is known about `locomote` or `push` under the full loop.
- Iterations, not simulation steps, were held equal across methods. Runs that cache
  more repeat designs (the Builders) used fewer simulation steps.
- The 0.45 m hurdle was chosen from a quick full-throttle test of six hand-made
  bodies, not from a study of the design space.

## Recommendations

In priority order.

### 1. Make the benchmark discriminating

Until random search stops finding the answer in its first batch, no change to the
Builder can be shown to help. Options, cheapest first:

- **Raise the hurdle to 0.6 m.** In the full-throttle test only one of six hand-made
  bodies (large front wheel, small rear wheel) cleared it; plain two-big-wheel cars
  did not.
- **Restrict wheels** to one or none, so the answer must use limbs or springs.
- **Add a gap or a staircase task**, where reach and timing matter more than wheel size.
- **Score a design on several tasks at once**, so specialists lose to generalists.

Accept a task only if, in a 48-design random batch, the best fitness is far below what
the best method reaches after 30 iterations.

### 2. Reduce evaluation noise and add seeds

- Adapt each promoted design from two or three seeds and take the mean, or adapt for
  longer; the same body should not score 164 and 147.
- Run at least three seeds per method and plot the range.
- Log simulation steps and compare methods at equal steps, not equal iterations.
- Log every design's screening fitness and adapted fitness, so the rank correlation
  between the two stages can be measured directly.

### 3. Fix or drop the shared Controller

It is the weakest component. Either make it earn its place or simplify:

- Train it more per iteration (it gets 6 updates of 56 episodes against 112 updates
  spent on adaptation) and for longer before the search starts.
- Distil the adapted copies back into it instead of discarding them.
- If screening still does not predict adapted fitness after that, remove the
  screening stage and use successive halving on adaptation instead: adapt all
  designs for 2 updates, keep the top half, repeat.

### 4. Understand the Builder fix

- Run top-heavy rewards alone and imitation alone to see which one prevents collapse.
- Anneal the imitation weight, or imitate one elite per archive cell rather than the
  six fittest, to recover the diversity v2 lost.
- Try the Builder as a proposal distribution inside the evolutionary loop: it suggests
  mutations, the archive does selection. Evolution was the strongest baseline here
  and the cheapest to run.

### 5. Then widen the design space

Only after the above: designable spring stiffness and rest angle, more part types,
larger part budgets. A bigger space is what should eventually make a learned Builder
worth its cost over random search.

## Reproducing

```
python -m codesign.train --task hurdle --builder ppo --n_outer 30 --workers 6 --out runs/hurdle_ppo_v2
python -m codesign.train --task hurdle --builder evo --n_outer 30 --workers 6 --pretrained runs/hurdle_ppo_v2/pretrained.pt --out runs/hurdle_evo
python -m codesign.train --task hurdle --builder random --n_outer 30 --workers 6 --pretrained runs/hurdle_ppo_v2/pretrained.pt --out runs/hurdle_random
python -m codesign.render curves runs/hurdle_ppo_v2 runs/hurdle_evo runs/hurdle_random --out runs/curves.png
```

Builder v1 corresponds to `--reward rank --n_imitate 0`. See [DESIGN.md](DESIGN.md)
for the system design and [README.md](README.md) for setup.
