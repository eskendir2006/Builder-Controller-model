# 2D Morphology and Control Co-Design: revised design

This revises `../2D Morphology and Control Co-Design RL Architecture.pdf`. The
two-level idea is kept: a **Builder** policy assembles a robot part by part, and
a **Controller** policy drives it in a 2D physics simulation. What changed is how
a design's fitness is measured, how much each outer step costs, and several
details the original left ambiguous or that could not work as written.

## What changed, and why

| Original spec | Problem | Revised design |
|---|---|---|
| Candidates adapted one after another on the shared Controller | Later candidates get a better-trained controller, so fitness depends on evaluation order | Every candidate is adapted on a **private copy** of the same Controller snapshot, in parallel; the copy is discarded |
| Fitness = median − 0.25·IQR of the last 10 training epochs | Those points are correlated and still rising; the IQR penalises designs that are learning fast | Freeze the adapted copy and score it on **fixed held-out seeds**: mean − 0.5·std − part cost |
| Raw fitness as Builder reward | Fitness drifts up as the Controller improves; archive scores go stale | Builder reward is the **rank within the batch**; archive elites are re-scored every iteration |
| 8 designs per Builder update, each fully adapted | Too few samples for PPO; about 2 minutes per update | **Two-stage evaluation**: 48 designs screened zero-shot, the best 9 plus 3 random ones adapted |
| Top-32 archive by fitness | Collapses to near-duplicates | **One elite per cell** of (part count, wheels, motor limbs, has spring) |
| 2-layer GNN Controller | Reaches 2 hops; an 8-part chain has diameter 7 | **Transformer over parts** with a learned attention bias per tree distance |
| Factored Builder action with independent heads | Slot validity depends on the chosen parent, so independent masks are wrong | **Autoregressive** parent → slot → kind → scale, each masked given the earlier choices; explicit STOP |
| Bounding-circle overlap mask | Rejects many valid beam layouts | Exact oriented-box and circle tests with a small tolerance |
| Part cost λ = 0.5 against a +100 bonus | Negligible | 2 points per part on a score in [−100, 200] |
| Box2D | pybox2d wraps an older Box2D that, as far as I know, lacks rotary springs (not verified here) | **Pymunk** (Chipmunk2D, also allowed by the spec), which has damped rotary springs |
| Weld joints | Stiff joints add solver error | Welded beams are merged into the parent's rigid body |
| ±2% perturbation | Too small to expose flukes | ±10% positions, ±20% friction, ±10% motor torque, ±15% hurdle height |
| Goal bonus could be collected by a fly-through | Stated intent, unspecified mechanics | 25 consecutive steps in the zone ends the episode with the bonus, once |
| No instability handling | Physics exploits | Speed, spin, height and NaN guards end the episode with score −100 |
| No baselines | Cannot tell whether the Builder learns | **Random** and **evolutionary** proposers share the identical evaluation pipeline |

## System

### Parts (`morph.py`)

A design is a tree rooted at the chassis, at most 8 parts.

- **Chassis**: 1.0 × 0.4 box with six slots (front, rear, top, bottom, bottom-front, bottom-rear).
- **Driven wheel**: radius 0.2 / 0.3 / 0.45, velocity-controlled motor at the hub. At most four.
- **Beam**: length 0.4 / 0.6 / 0.9, five slots (three at the tip, two at the middle). Its joint is one of
  welded, motor (position servo, ±1.2 rad), soft spring or stiff spring (passive).

An addition is legal if the slot is free, the wheel quota is not exhausted, and
the new part does not penetrate any part other than its parent by more than
0.06. Designs are identified by a canonical tree key, so the same robot built in
a different order is recognised as a duplicate.

### Simulation and tasks (`sim.py`)

50 Hz control, 4 physics substeps, at most 400 steps (8 s). Parts of one robot
do not collide with each other.

- `locomote`: reach a goal 10 m away and stop in it.
- `push`: push a block from 2.5 m into a zone at 7 m and leave it there.
- `hurdle`: as `locomote`, with a 0.45 m high step at 4 m. At full throttle only bodies with two driven wheels, at least one of them large, get over it; at 0.25 m every body did, so the task did not test design.
- `gap`: a 1.1 m wide, 1 m deep pit at 4 m. Needs big wheels or a long wheelbase.
- `tunnel`: a 0.62 m high ceiling from 3 m to 7 m. Rules out big wheels.
- `stairs`: four 0.18 m steps up, 0.9 m tread.
- `course`: a 1.0 m gap at 2.5 m, then a 0.62 m tunnel from 5 m to 8 m. The two pull against each other.

Single obstacles turned out to be solved by a two- or three-part body, which
random search finds within one iteration (1.5–3% of random bodies always
succeed under a scripted controller). On `course` none of 400 random bodies
succeeded, and enumeration found no body with one or two added parts that
succeeds on every seed; a five-part long car always does. `python -m
codesign.calibrate` reproduces these numbers.

Terrain is a set of boxes (`terrain.py`); the observation carries ground height
and ceiling clearance at eight points from 0.5 m behind to 3 m ahead of the
chassis instead of hurdle-specific features. This changes the observation size,
so controller weights from before this change do not load.

Controller reward per step: progress toward the goal (10 in total), an approach
term for `push`, +10 on success, and small penalties on mechanical work and
command jitter. The **score** used for design fitness is separate and unshaped:
100 × fraction of distance covered, plus 50 for success, plus up to 50 for
finishing early.

Each part observes its joint angle and speed, body orientation, position and
velocity relative to the chassis, ground contact, previous command, motor
torque, a static description of itself (kind, size, slot, rest pose), and the
global task state (chassis motion, goal, block, hurdle, task, time left).

### Networks (`models.py`)

Both use the same encoder: a pre-norm transformer over part tokens, with
padding masked and an attention bias learned per tree distance.

- **Controller** (3 layers, width 64): one Gaussian command per actuated part and a value from
  pooled tokens. Unactuated and padded parts are excluded from the log-probability.
- **Builder** (2 layers, width 128): parent-or-STOP, then slot, kind and scale.

### Training loop (`train.py`)

After pre-training the Controller on random designs, each outer iteration:

1. The Builder proposes 48 designs.
2. **Screen**: each unique design is scored zero-shot with the shared Controller (4 episodes).
3. **Adapt**: the top 9 by screening, 3 random others, and the 2 stalest archive elites are each
   fine-tuned for 8 PPO updates on a private Controller copy in a worker process, then scored
   deterministically on 8 seeds (new ones each iteration). Scores are cached for 10 iterations.
4. **Builder update**: unadapted designs are credited their screening fitness plus the batch's
   median adaptation gain. Unique designs earn top-heavy rank weights in [−1, 1] (only the
   better half gets credit), plus a novelty bonus `0.3 / sqrt(1 + proposals so far in the
   design's archive cell)`; each copy of a design is weighted 1/copies. PPO with a KL early stop
   (0.02), an entropy bonus that adapts to hold about 2 nats per construction step, and an
   imitation term (weight 0.3) towards the six best archive designs. When a converged batch
   leaves free adaptation slots, the best cached designs are adapted again on the iteration's
   new seeds and their cached fitness becomes the running mean.
5. **Shared Controller**: 6 PPO updates on a mix of 50% adapted candidates, 30% archive elites,
   20% random designs. With `--distill true`, every adapted copy that beat the shared
   Controller's zero-shot fitness on its own design then becomes a teacher: every 4th step of
   its evaluation episodes, with its actions, trains the shared Controller's mean action
   (2 epochs, squared error over actuated parts). Off by default; see below.
   `screen_corr` in the log is the rank correlation between zero-shot and adapted fitness
   of the adapted designs.

At the end, the top five archive designs are adapted for 24 updates and scored
on 32 seeds never used during the search.

### Measuring progress

- Every `holdout_every` iterations the top three archive designs are adapted and
  scored on 16 of those unseen seeds; this is the headline curve, because
  `archive_best` is inflated by selecting the luckiest of many noisy scores.
- Eval seeds rotate every iteration (`rotate_eval_seeds`), so a design cannot
  stay in the archive on the strength of one lucky seed set.
- `env_steps` counts the control steps the search simulates (screening,
  adaptation, shared training; not pre-training or measurement). Compare
  methods against it, and cap it with `max_env_steps` for equal budgets.
- `compare.py` runs methods x seeds from a shared pre-trained controller per
  seed and reports means with 95% t-intervals.

`--builder random` and `--builder evo` (mutation of archive elites) replace
step 1 only.

### Builder collapse

The first PPO runs collapsed: by iteration 29 the Builder proposed 7 distinct designs
out of 48, entropy fell from 4.3 to 0.7, and the batch mean stayed near 30.
A Builder-only loop on a hurdle-like fitness (rare passing bodies at ~150, the rest
~30 minus part cost) reproduces this. The main cause is the reward: centred ranks
turn the 120-point pass/fail gap into one rank step, while the part cost orders
the many failing designs consistently, so the steadiest signal is "fewer parts"
and the Builder converges on small bodies that cannot pass. NES-style top-half
utilities remove the signal among poor designs. In that loop (3 seeds, 40
iterations) the batch mean rose from 33 to 127 instead of staying at 30, and 12
designs per batch stayed distinct instead of 3. Deduplication, novelty, the KL
stop and the adaptive entropy bonus slow the remaining narrowing.
The imitation term towards archive elites came from a separate branch and was
merged after these measurements. In the same loop with the combined update (3 seeds), the
imitation term raised the batch mean at iteration 9 from 58 to 82 and at iteration 39 from
102 to 129, with 33 of 48 designs still distinct and entropy at its 2.0 target.

### Results on `course`

Three seeds, 20 iterations each (`results/course`). Best design's final fitness,
mean ± 95% interval: fixed Builder 54.1 ± 51.4 (two of three seeds found bodies
that succeed 31% and 62% of the time), random 45.5 ± 40.8, old Builder
41.9 ± 8.0, evo 38.3 ± 10.9; the old Builder and evo never succeeded. The
hand-built long car scores 122.7 after the same adaptation, so the search, not
the controller, is the bottleneck. More seeds are needed before the fixed
Builder's lead is significant.

### Distilling adapted copies: no benefit on `course`

Reusing the adapted copies' experience looked promising, since each iteration
throws away about 14 of them. A paired check (seed 0, 8 iterations, same
pre-trained Controller, `runs/distill_check`) found nothing to reuse:

| | Distillation | No distillation |
| --- | --- | --- |
| `screen_corr`, mean over iterations | 0.90 | 0.93 |
| Probe score, last iteration | 7.4 | 13.2 |
| Held-out best, iteration 8 | 39.1 | 39.8 |
| Final fitness (success) | 38.7 (0%) | 41.0 (0%) |

The median adaptation gain per iteration was between −1.7 and +1.1 fitness
points, and the distillation loss stayed near 0.007: eight PPO updates barely
change the copies, so the teachers act like the student. Screening already
ranks designs almost as adaptation does (0.93), so a better shared Controller
could not have helped the search much. On this task the search is limited by
finding the rare bodies that pass, not by the Controller.

## Known limitations

- Screening favours designs the current Controller already handles; three random promotions per
  iteration are the only counterweight.
- One task per run. The Builder already receives a task one-hot, but nothing trains across tasks yet.
- Spring stiffness and rest angle are fixed per kind rather than designed.
- The Controller reads no history beyond its previous command.

## First experiment (hurdle task, one seed per method)

Four 30-iteration runs from the same pre-trained Controller, 6 workers, about
75 to 90 minutes each. "Final" is the best design re-adapted for 24 updates and
scored on 32 seeds never used in the search.

| Proposer | Final fitness of best design | Success | Mean fitness of proposals, last iteration |
|---|---|---|---|
| Builder, first version (plain ranks) | 162.0 | 100% | 30 |
| Builder, fixed (top-heavy weights + elite imitation) | 153.5 | 100% | 111 |
| Evolutionary (mutate archive elites) | 164.4 | 100% | 52 |
| Random | 163.0 | 100% | 3 |

What this shows:

- **Every method finds the same answer**: a large driven wheel on the front slot plus a second
  driven wheel. Random search found it too, so the hurdle task does not separate the methods on
  best design. The search space (8 parts, 4 part types) is small enough to stumble on it.
- **Best-design differences are within controller-training noise.** The identical design
  (large front wheel, mid rear wheel) scored 164.4 in the evolutionary run and 146.6 in the fixed
  Builder run. One seed per method cannot rank them.
- **The first Builder collapsed.** It ended up proposing a single mid wheel (fitness 32, reaches the
  hurdle and stops) 75% of the time and never proposed any archive design above 145. Plain rank
  rewards flattened the gap between 32 and 160, and nothing tied it to the archive.
- **The fix worked on what it targeted.** With top-heavy weights and imitation of the six best
  archive designs, the Builder proposes two-wheel hurdle-clearing bodies about 70% of the time and
  its mean proposal fitness reached 111, the highest of any method.
- **The shared Controller did not become a generalist.** Its zero-shot score on eight fixed random
  designs stayed between 5 and 14 in every run, so screening is weakly informative and adaptation
  does most of the work.

Next steps this points to: a task where the answer is not two wheels (taller hurdle, gap, or a
wheel-free part budget), several seeds per method, and more shared-Controller training per
iteration.
