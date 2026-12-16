# Roadmap

Where this project could go next, and why. It is ordered by expected
information per unit of compute, not by how impressive each idea sounds.
`docs/technical-report.md` holds the measurements; `docs/experiment-log.md`
holds the run-by-run record.

## Where we are (2026-12-16)

| Solution | Official mean progress |
|---|---|
| AutoAscend (symbolic reference) | 0.1122 |
| Hierarchical GRU, 8 options (current submission) | **0.00370** |
| Flat gamma-0.999 GRU | 0.00240 |
| Flat shaping-50 GRU | 0.00123 |
| Movement-first curriculum | 0.00103 |

The learned agent reliably learns movement and exploration, occasionally
clears two or three dungeon levels, and then dies or starves. It is roughly
30x below the symbolic baseline.

What the experiments have established:

- **Variance is large.** Two runs of the identical shaping-50 command scored
  0.00363 and 0.00123. Any single 15-seed eval is weak evidence.
- **Only two changes moved the official number**: a longer discount horizon
  (gamma 0.999) and the learned option hierarchy. MoE, dense shaping, a
  larger no-op penalty, the action curriculum and exploration decay did not.
- **The policy collapses late in training.** No-op fraction reaches 1.0 and
  turns per step 0.0 in several runs. The best-checkpoint selection hides this
  from the submission but wastes half the run.
- **Survival is unlearned.** Starvation is a common death; the agent never
  eats or retreats on purpose.
- **Descent is the bottleneck.** Inspection shows 60-95% no-op actions and
  episodes that never step on a remembered stairs cell. When it does find
  stairs, it can press `>`.
- **Compute is small.** 2M transitions per candidate against NetHack's
  horizon, with 32 envs and one RTX 3050.

## How to choose

Principles from `AGENTS.md`: learning over scripting, measured improvements
over architectural speculation, reproducibility over anecdote, generalization
over public-seed tuning, actual ascension over proxy metrics.

Practical decision rules:

1. **Only promote on the official 15-seed batch**, and treat a difference
   below the seed-noise band as no result.
2. **Diagnose before building.** Each structural idea should name the failure
   it fixes and the metric that would show it worked.
3. **Prefer changes that help every later experiment** (measurement,
   throughput, diagnostics) over one-off wins.
4. **Keep the inference path NumPy-only.** The arena image has no PyTorch.

## Routes at a glance

| # | Route | Why now | Cost | Evidence that would promote it |
|---|---|---|---|---|
| 1 | Evaluation rigor | Effects are smaller than noise | Low | Same ranking under paired seeds and more episodes |
| 2 | Action-space factoring | 60-95% of actions are wasted; 121 flat actions mix commands and prompt replies | Medium | Lower no-op fraction, higher median depth |
| 3 | Hierarchy v2 (option-critic) | Hierarchy is the best result so far, manager commits weakly | Medium | Option entropy below uniform, better official score |
| 4 | Memory and exploration | Stairs are remembered, not seen; GRU memory is 256 floats | Medium | Reaching stairs more often, deeper training rollouts |
| 5 | Survival and long-horizon value | Starvation and short effective horizon | Low-medium | Longer episodes, fewer starvation deaths, depth gain |
| 6 | Scale | 2M steps is small for NetHack | High | Higher score at 10M+ steps |
| 7 | Generalization | One identity only; the north star is a generalist | High | Transfer across identities and held-out seeds |
| 8 | Deeper hierarchy / model-based | Not justified yet | Very high | Only after 3-5 plateau |

## 1. Make measurements trustworthy

**Why.** Identical configs differ by 3x. Until the noise is characterised we
cannot tell a real improvement from a lucky seed, and every later route
depends on this.

**What.**
- Evaluate checkpoints on the full 15 public seeds internally, not 5, and
  keep the same seed set across candidates so comparisons are paired.
- Record per-seed outcomes and report median and max, not only the mean.
- Re-evaluate the previous submission whenever a new one is promoted, to
  estimate the same-checkpoint variance.
- Archive every official eval JSON under `experiments/results/` (already
  started) and derive the summary tables from them.

**Risk.** More eval cost per run, but it is minutes against an hour of
training.

## 2. Action-space structure

**Why.** The action space is 121 flat indices mixing compass moves, commands,
and text replies to prompts. The measured no-op fraction is 60-95%, and the
policy spends long stretches in prompt/menu loops (ESC, MORE). A flat
categorical has to relearn that "eat" is followed by an item letter.

**What.**
- Factor the policy into a command head and an argument head (item letter,
  digit, y/n), with the argument distribution conditioned on the command's
  prompt.
- Or an autoregressive action head over action groups.
- Feed the prompt state (`misc`, message) into the argument head.
- Keep the learned decision: the model still chooses commands and arguments;
  only the output factorization changes.

**Why it might work.** It shrinks the effective branching factor and makes
short action sequences explicit, which is exactly where the agent wastes
steps.

**Risk.** The arena expects a single integer action, so the factors must
compose to one index. The 121-action table also includes odd keys; a grouping
must be derived from NLE's action definitions, not invented.

## 3. Hierarchy v2: option-critic

**Why.** v1 options gave the best official score (0.00370) with a manager that
barely commits (option entropy 1.84 of 2.08) and a fixed 16-step duration. That
is the strongest positive signal in the project, and the current version
leaves the interesting part of the idea unused.

**What.**
- Learned termination: a Bernoulli head that ends an option early, trained
  with the option-level advantage (option-critic / actor-critic over options).
- A manager value head, so the high-level advantage is a real option return
  rather than the mean of step advantages.
- Option-specific low-level memory or sub-policies, once utilisation is
  non-uniform.
- Log option duration, termination rate and per-option return.

**Why it might work.** It lets the manager adapt the timescale to the
situation instead of a fixed 16 steps, and it gives the manager a correct
learning signal.

**Risk.** Option collapse (one option for everything) or uniform usage. The
load-balancing and entropy diagnostics are already in place.

## 4. Memory and exploration

**Why.** NetHack is partially observable and the agent must remember stairs,
items and maps. The GRU carries 256 floats. The exploration bonus resets its
visit counts at death, which can make dying attractive, and the agent seldom
reaches stairs.

**What.**
- Keep novelty counts across episodes for an env (lifelong rather than
  episodic exploration), or use a separate episodic/lifelong split.
- RND or a learned curiosity bonus instead of the position-count bonus.
- An explicit egocentric memory map: visited mask plus remembered glyphs,
  fed as extra channels. This is observation plumbing, not a gameplay rule.
- Longer memory: a transformer over recent frames, or a larger recurrent
  state, once the memory limit is demonstrated.
- Message grounding: encode the message as tokens rather than a bag of bytes.

**Why it might work.** Remembering where stairs were is the documented reason
descent is hard. More memory and better novelty should increase coverage of
each level.

**Risk.** Exploration bonuses can reward dying or wall-hugging; the count
reset bug is an example. Always check the depth and no-op curves together.

## 5. Survival and long-horizon value

**Why.** Starvation is common, and gamma 0.999 only gives an effective horizon
of about 1,000 steps against episodes that last thousands of turns. Survival
is currently only weakly represented in the value target.

**What.**
- Try gamma 0.9995 and lambda 0.99 (currently lambda 0.95).
- Auxiliary heads that predict HP, hunger, turns-to-death and next-depth
  (learned predictions, not rules).
- Reward normalization or a separate value head for the official progress
  potential.
- Diagnose the late no-op collapse: an entropy floor, a KL target, or an
  explicit penalty for long runs without a turn. The no-op penalty at 0.1
  already failed, so measure rather than turn the knob again.

**Why it might work.** These extend credit assignment and give the model
denser self-supervised signal without hand-coded behaviour.

**Risk.** Reward shaping can change the objective; keep every auxiliary term
documented and evaluate against official progress, not training reward.

## 6. Scale

**Why.** 2M transitions is tiny for a game that takes millions of steps to
ascend. Every 2M-step run has plateaued at depth 1-3 officially.

**What.**
- Longer runs (10M-50M) with periodic best-checkpoint eval.
- More parallel envs (32 -> 128), which needs more CPU or a distributed
  collector; Ray is the natural fit.
- Population-based training or MAP-Elites through the NetHackers harness,
  keeping diverse elites instead of one best checkpoint.

**Why it might work.** The cheapest reliable lever when algorithms have
plateaued. The report already names compute as a bottleneck.

**Risk.** Expensive, and may reveal that the architecture, not the budget, is
the limit. Run it after routes 2-5 have been tried at small scale.

## 7. Generalization

**Why.** The agent is trained on one identity (`val-dwa-law-fem`). The goal is
a generalist, and the hub's headline objective is the mixed `random` identity
set. A policy that only works for one build is a local optimum.

**What.**
- Train on a handful of identities, then on `random`.
- Held-out identities and private seeds as the only real test.
- Per-identity leaderboards to keep diversity.

**Why it might work.** Multi-task data may also improve the shared
representation, and it is what the evaluation ultimately measures.

**Risk.** Slower per-identity learning. Do it once a single-identity policy
reliably clears several levels.

## 8. Deeper hierarchy and model-based learning

**Why.** These are the tools for long-horizon planning once the basics work.

**What.** Nested options (a manager over managers), a learned world model with
latent imagination, or option-level search at inference.

**Why not yet.** There is no evidence that the bottleneck is the depth of the
hierarchy rather than perception, exploration or survival. Adding layers now
would be architecture speculation.

## Diagnostics (continuous)

- Replay inspection: why do episodes end? Which actions dominate? Does the
  agent ever stand on remembered stairs?
- Option utilisation per episode and per identity.
- Per-seed scatter plots instead of only means.
- A regression suite of fixed seeds so a change that helps one seed and
  hurts another is visible.

## What success would look like

Short term: median official depth above 1, then a stable Dlvl:2-3 with Xp
gains. Medium term: the learned agent beats its own noise band on the
`random` objective and transfers to held-out identities. Long term: actual
ascension, with the full NetHackers evaluation as the authority.

## Explicitly not planned

- A hand-written NetHack player wrapped in a network. It would score better
  and answer a different question.
- Distillation from AutoAscend as the main path. It imports symbolic
  strategies and muddies whether the system learned them; at most it is a
  diagnostic upper bound.
- Optimising on public seeds without held-out checks.
