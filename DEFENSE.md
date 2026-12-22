# Defense guide

Slides: the deck "Co-designing a robot's body and controller with RL" (shared
separately). Report: [FINAL_REPORT.md](FINAL_REPORT.md).

## Before the defense

1. Fill in team names on the cover, the contributions slide and section 9 of the report;
   confirm or edit the AI-use statement (report section 8).
2. On the presenting laptop, from the repository root:
   ```
   .venv\Scripts\python -m pytest -q tests/test_sim.py
   .venv\Scripts\python -m codesign.demo play results/course/agents/ppo-final.pkl --vs results/course/agents/evo.pkl --episodes 1
   ```
   The first checks that the install works (under a minute); the second should open a window.
3. Have the backup recordings open in a browser tab:
   `results/course/demo/demo_seeds_0-4.gif` and `demo_seeds_5-9.gif` (first ten seeds, in order).

## Live demo (2 minutes)

```
.venv\Scripts\python -m codesign.demo play results/course/agents/ppo-final.pkl --vs results/course/agents/evo.pkl --episodes 5
```

- Top: the final code's best body (a long motor limb carrying two small wheels, plus a small
  wheel on the chassis) with its own adapted controller. Bottom: the best body evolutionary search found, on the same layouts.
- Seeds are offsets from 3,000,000,000: never used in training, search or scoring.
- Say what to watch: it crosses the gap, passes under the tunnel, stops in the
  yellow zone. Success = chassis in the goal zone for 0.5 s; the status line turns green.
- Seeds are not picked: they start at 0. On the first 20 demo seeds the learned body succeeded
  18 times (fails on seeds 1 and 10) and the evolutionary body 0 times. Its held-out success
  rate is 84%, so a failure live is normal: say so.
- `--speed 4` plays faster; `--first 5` starts at seed 5.
- If the window does not open, show the GIFs.

## Likely questions

**What exactly is the agent learning?** Two policies. The Builder learns which body to build,
one part at a time. The Controller learns motor commands for any body. Both are PPO.

**Why RL rather than supervised learning or optimisation?** There is no dataset of good robots,
the reward comes only at the end of an episode, and contact physics and discrete design choices
have no usable gradient. We can only try things in a simulator and learn from the outcome.

**What is the state, action, reward, termination?** See the two MDP slides. Controller: per-part
joint and motion features plus a terrain scan; one command in [−1, 1] per motor; progress
reward plus success bonus; ends on success, after 8 s, or if the physics becomes unstable.
Builder: the partial tree; parent → slot → kind → size, masked to legal choices; fitness
at the end; ends on STOP or 8 parts.

**Why PPO?** Stable and standard. It handles both continuous actions (Controller) and a
masked, multi-step categorical action (Builder) with the same code. The clipped objective
stops a single noisy batch from wrecking the policy.

**What is GAE / the clip?** GAE(λ = 0.95) mixes n-step returns to trade bias for variance in the
advantage estimate. The clip (0.2) bounds how far the new policy's probability ratio can move
from the old one in one update.

**Why a transformer?** Bodies have 1 to 8 parts. A transformer over part tokens takes any number
of them. An attention bias by tree distance tells it which parts are connected.

**How is fitness defined, and why the std and part terms?** Mean score − 0.5 × std − 2 per
part. The std term prefers bodies that succeed reliably over ones that sometimes get lucky.
The part term prefers simpler bodies.

**Is the learned Builder better than random search?** Its mean is higher (66.4 with the final
code, 54.1 without imitation, vs 45.5), and on one seed it found a body that beats the
hand-built car (117.9 vs 103.8). But the 95% intervals overlap: with three seeds, the
difference is not significant. We would need 5–8 seeds.

**Why do the intervals look so wide?** Three seeds, and t with 2 degrees of freedom is 4.30. One
seed finding a passing body or not changes the final fitness by about 30 points.

**How do you know the agent generalises?** Final scores are on 32 seeds never used during
training or search, with randomised gap width, clearance, friction and torque. The demo uses
yet another seed range.

**What is the Builder collapse?** With rank rewards the Builder converged on cheap bodies that never
pass: the 2-point part cost was certain, while the 120-point success was rare. Rewarding
only the better half of each batch fixed it. Deduplication, a novelty bonus, a KL stop and an
entropy floor keep it diverse. In a Builder-only test: 3 → 33 distinct bodies, batch mean 30 → 129.

**What is the baseline?** Random search and evolutionary search. They replace only the
Builder and share the controller, budget and scoring. A hand-built five-part long car
shows what a good body achieves.

**What failed?** With the final code, on seeds 0 and 2 the Builder never found a passing body. Distilling
the adapted controllers into the shared one did not help, because adaptation barely changes
them.

**What would you do next?** Spend the budget on proposing more bodies instead of adapting them.
Run more seeds. Only then consider 3D.

**Is it reproducible?** Every run has its config, a full log, final scores and the commit it came
from. `python -m codesign.compare run ... && python -m codesign.compare plot ...`
regenerates the table and figure (README). Seeds fix the randomness.

**How long does training take?** About 2 hours per run (20 iterations, 10–12.5 million simulated
steps) on a 16-core CPU with 4 worker processes.

## One-minute summary

We train two agents together. One builds a 2D robot, one drives it, both with PPO. The task, a
gap followed by a low tunnel, needs a well-designed body: no random body passes reliably.
Over three seeds the learned Builder has the best mean and is the only method that found
passing bodies on two seeds, but with three seeds that is not significant. The main lesson:
finding the right body is the bottleneck; once found, the controller learns to drive it.

## Which code produced the numbers

`ppo-final` (results/course/ppo-final_s*) is the final code on `main` (commit a3ffad1),
with the imitation term. The other course runs ran before it was merged: `ppo-fixed`
is the Builder with top-half utilities, deduplication, novelty, KL stop and entropy
floor, but no imitation (its `config.json` has no `n_imitate`). All runs of one seed
start from the same pre-trained controller. If asked, say this directly.
