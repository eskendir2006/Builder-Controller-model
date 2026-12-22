# Co-designing a robot's body and its controller with reinforcement learning

Final report, December 2026. Team: *[names]*. Code, results and running
instructions: [README.md](README.md). The endterm report is [REPORT.md](REPORT.md).

## 1. Problem, and why reinforcement learning

A robot's body decides what its controller can achieve: a car with small wheels
cannot climb a step, and a tall one cannot pass under a low ceiling. We learn
both at once. A **Builder** policy assembles a 2D robot part by part (wheels,
beams, motor limbs, spring limbs), and a **Controller** policy drives whatever
body it is given through a physics simulation.

Both are sequential decision problems with delayed, non-differentiable reward:

- the Controller chooses motor commands 50 times a second, and whether it
  reaches the goal is known only seconds later, through contact physics with no
  usable gradient;
- the Builder makes up to 7 dependent choices (each part must fit where the
  previous ones left room), and learns only after the finished body has been
  driven.

There is no dataset of good robots and no model to plan with, only a simulator
to try things in, which is the setting RL is for.

## 2. Environment

The simulator is Pymunk (Chipmunk2D) at 50 Hz with 4 physics substeps. The
headline task, **`course`**, is a 1.0 m wide, 1 m deep gap at 2.5 m, then a
tunnel with 0.62 m of clearance from 5 m to 8 m, then a goal zone at 10 m.
The gap needs big wheels or a long wheelbase; the tunnel rules out big wheels.
Every episode randomises positions (±10%), friction (±20%), motor torque (±10%),
gap width (±10%) and tunnel clearance (±5%).

### Controller MDP (one episode = one body driving the course)

| | |
| --- | --- |
| **State** | One token per part, at most 8, 73 numbers each: joint angle and speed, part orientation, position and velocity relative to the chassis, ground contact, previous command, motor load (12); the part's static description: kind, size, slot, rest pose (25); shared task state: chassis motion, goal distance, ground height and ceiling clearance at 8 points from 0.5 m behind to 3 m ahead, task, time left (36). |
| **Action** | One number in [−1, 1] per actuated part: target speed of a driven wheel, target angle of a motor limb. Unactuated parts (chassis, beams, springs) are masked out. |
| **Transition** | Pymunk physics, 4 substeps of 5 ms per action. Springs are passive. |
| **Reward** | Progress towards the goal (10 in total over the full distance), +10 on success, small penalties for mechanical work (2·10⁻⁴·\|command × joint speed\|) and command jitter (2·10⁻³·Δcommand²), −5 if the simulation becomes unstable. |
| **Termination** | Success: the chassis stays in the goal zone for 25 consecutive steps (0.5 s). Time limit: 400 steps (8 s). Instability: speed, spin, height or NaN guards. |

A separate, unshaped **score** in [−100, 200] judges a body: 100 × fraction of
the distance covered, +50 for success, and up to +50 more for finishing early.

### Builder MDP (one episode = building one body)

| | |
| --- | --- |
| **State** | The partial design as a tree: one token per part with its static description, parts left, and the task. |
| **Action** | Parent part or STOP, then slot, then kind (wheel, welded beam, motor limb, soft or stiff spring limb), then size. Chosen in that order, each masked to what is still legal given the earlier choices (free slot, at most 4 wheels, no overlap with other parts). |
| **Transition** | Deterministic: the part is attached. |
| **Termination** | STOP, or 8 parts. |
| **Reward** | Only at the end. The body's **fitness** = mean score − 0.5 × std − 2 per part, measured after adapting a controller to it (section 3), turned into a within-batch utility. |

## 3. Algorithm and baselines

Both policies use **PPO** (clipped surrogate, γ = 0.99, GAE λ = 0.95, learning
rate 3·10⁻⁴) on a transformer over part tokens with an attention bias per tree
distance, so one network handles any body. The Controller has 118k
parameters, the Builder 520k.

Each outer iteration:

1. The Builder proposes 48 bodies.
2. **Screen**: every distinct body is driven zero-shot by the shared Controller (4 episodes).
3. **Adapt**: the 9 best by screening, 3 random others and 2 stale archive elites are each
   fine-tuned for 8 PPO updates on a private copy of the Controller, in parallel, then scored on
   8 seeds. A copy never affects another body's score.
4. **Builder update**: PPO on the construction decisions. Reward = top-half utility of each
   body's fitness within the batch (only the better half gets credit), plus a novelty bonus for
   rarely proposed body types; duplicates count once; KL early stop; an entropy bonus that rises
   when entropy drops below a target. The final code also adds an imitation term towards the six
   best bodies found (section 6); section 5 reports the Builder with and without it.
5. **Shared Controller update**: 6 PPO updates on a mix of new candidates, archive elites and
   random bodies.

An archive keeps the best body per cell (parts, wheels, motor limbs, has spring).
Final evaluation: the top bodies are adapted for 24 updates and scored on 32
seeds never used during the search.

**Why PPO**: continuous actions, variable-size bodies, and a stable, well
understood on-policy method that works with masked, autoregressive action spaces.

**Baselines** replace only step 1 and share everything else, including the
evaluation budget: **random search** (uniformly random legal bodies) and
**evolutionary search** (mutate a random archive elite). A **hand-built
five-part long car** gives a reference for what a good body achieves.

## 4. Experimental setup

`course` task; 20 outer iterations per run; 3 independent seeds per method (0, 1,
2); within a seed, all methods start from the same pre-trained Controller. About
10–12.5 million simulated control steps per run; 2 hours per run on a 16-core CPU
with 4 worker processes. All runs: [results/course](results/course).

## 5. Results

![Held-out fitness against simulated steps, and final fitness per run](results/course/compare.png)

| Method | Seed 0 | Seed 1 | Seed 2 | Mean ± 95% CI | Std | Success of best body |
| --- | --- | --- | --- | --- | --- | --- |
| **Learned Builder, final code** | 40.5 | **117.9** | 40.9 | **66.4 ± 110.6** | 44.6 | 28% (0 / 84 / 0%) |
| Learned Builder, collapse fix without imitation | 39.1 | 45.5 | 77.7 | 54.1 ± 51.4 | 20.7 | 31% (0 / 31 / 62%) |
| Random search | 33.6 | 38.7 | 64.2 | 45.5 ± 40.8 | 16.4 | 18% (0 / 0 / 53%) |
| Builder before the collapse fix | 42.3 | 44.9 | 38.5 | 41.9 ± 8.0 | 3.2 | 0% |
| Evolutionary search | 34.0 | 38.1 | 42.8 | 38.3 ± 10.9 | 4.4 | 0% |
| *Hand-built long car (reference)* | *104.0* | *103.3* | *104.2* | *103.8 ± 1.2* | *0.5* | *78%* |

"Final code" is the code submitted (`main`), with the imitation term; the other
rows ran before it was merged (section 6). Final fitness of each run's best body
after 24 adaptation updates, on 32 seeds
never used in the search. The long car is scored the same way, from each seed's
pre-trained Controller ([results/course/reference](results/course/reference/long_car.json)). The 95% interval uses Student's t with 2 degrees of
freedom.

What the results show:

- **With the final code, the learned Builder found the best body of the project.** On seed 1
  it built a four-part body (a long motor limb carrying two small wheels, plus a small wheel on
  the chassis) with fitness 117.9 and
  84% success, better than the hand-built long car (103.8, 78%). On seeds 0 and 2 it found
  nothing that passes (40.5 and 40.9). Its mean, 66.4, is the highest of all methods, but with
  three seeds and this spread the intervals overlap: the difference from random search is not
  statistically significant.
- **The fixed Builder without imitation** found passing bodies on two of three seeds (31% and
  62% success), but none as good as the long car.
- **The Builder fix matters.** Before it, the Builder converged on one big wheel plus one small
  part, which never passes (0% success on every seed).
- **The search, not the controller, is the bottleneck.** When the search finds a good body,
  the controller drives it well, even better than the hand-built one (seed 1 above). But
  each method finds such a body on at most one or two seeds in three; the long car, by
  contrast, reaches 103.8 from every seed's controller.
  Zero-shot screening already ranks bodies almost as adaptation does (rank correlation 0.93),
  and adaptation changes fitness by only about ±1.

## 6. From endterm to final

At the endterm, on a single hurdle, every method (including random search)
found the same winning body in the first iteration, and the Builder collapsed
onto a failing one. Since then:

1. **A task that needs design.** Terrain is now gaps, steps and ceilings. A scripted check
   (`python -m codesign.calibrate`) shows that no random body out of 400, and no body with one or
   two added parts out of 8,500, succeeds reliably on `course`.
2. **Trustworthy measurement.** 3 seeds per method, mean with 95% intervals, comparison at
   equal simulated steps, held-out scoring on unseen seeds, evaluation seeds rotated each
   iteration.
3. **Builder collapse found and fixed.** The cause was the reward: plain ranks let the steady
   2-point part cost outweigh the rare 120-point success. Top-half utilities fixed it (Builder-only
   test: batch mean 30 → 108); the other parts keep the Builder diverse. An imitation
   term from a parallel branch, merged afterwards, raises that test's batch mean further to 129
   and, on `course`, produced the best body of the project (section 5).
4. **A negative result.** Distilling the adapted controller copies into the shared one did not
   help, because adaptation barely changes them (now off by default).

![Every run of the project in the order it was run](results/history.png)

The whole project in one figure. On `hurdle` (endterm) every method reached
fitness above 150 with 100% success, often in the first iteration, so the task
could not separate them. On the harder `course` most runs end far below the
hand-built long car; only the learned Builder (both fixed versions) and random
search ever found bodies that pass, and one final-code run beat the long car.

## 7. Limitations and improvements

- **Three seeds are too few** to separate the learned Builder from random search; 5–8 seeds
  per method would.
- **Failure case**: with the final code, on seeds 0 and 2 the Builder never found a body that
  passes (40.5, 40.9). Like the old Builder, it settled on one big wheel plus small parts,
  which covers about half the course, to around the tunnel entrance, where a big wheel does
  not fit. Whether a run succeeds depends on finding a good body early enough to imitate.
- **Search finds a good body on only one seed in three.** Next: spend the budget on search
  instead of adaptation (more proposals per iteration), since adaptation barely helps.
- **Design space is small and discrete**: three sizes per part, fixed spring stiffness.
- **2D only.** A 3D version would be a stronger test, but only once a method clearly beats
  random search in 2D.

## 8. AI-use statement

*Draft for the team to confirm or edit.* We used Claude Code (Anthropic) as a
programming assistant throughout: it wrote most of the code, tests and
experiment scripts to our specifications, ran the experiments, and drafted this
report and the slides. We chose the project and its direction, reviewed the
code and results, resolved merge decisions, and checked every number reported
here against the saved logs in `results/`.

## 9. Contributions

| Member | Contribution |
| --- | --- |
| *[name]* | *[what they did]* |
| *[name]* | *[what they did]* |
