# PLAN

What to do next, written so a future coding agent can start without this
conversation. Read `docs/technical-report.md`, `docs/experiment-log.md` and
`ROADMAP.md` first; this file is the ordered execution plan, not the history.

## 0. Context

**Project.** A learned NetHack agent for the NetHackers arena. The submission
is in `learned-ascender/` and must run with NumPy only: the pinned arena image
has Python 3.11, NLE 1.3.0, NumPy, numba, SciPy and the AutoAscend extras, but
no PyTorch, einops or safetensors. Training happens on the host with PyTorch and
the same NLE 1.3.0.

**Layout.**
```
learned-ascender/           submission root (bot.py, ascender/, weights/)
  ascender/config.py        architecture constants + ModelConfig
  ascender/inference.py     NumPy forward pass (must mirror training/model.py)
  weights/model.npz         exported weights
  weights/config.json       exported ModelConfig
training/model.py           PyTorch AscenderNet (encoder, GRU, MoE, hierarchy)
training/ppo.py             rollout collection + PPO update
training/envs.py            vectorised arena-identical NLE envs + reward shaping
training/evaluate.py        internal evaluation
training/train.py           CLI trainer
training/export.py          torch state_dict -> npz
training/dashboard.py       read-only web dashboard on :8082
scripts/                    local eval, checkpoint export, policy inspection
tests/                      model, parity, bot contract, PPO smoke, shaping
deploy/                     systemd user units
experiments/results/        archived official eval JSONs
```

**Current best (2026-12-19).**
| Solution | Official mean progress |
|---|---|
| AutoAscend symbolic baseline | 0.1122 |
| `ppo-gru-hier-long` 56.3M checkpoint (submission) | **0.00677** |
| `ppo-gru-hier-long` 114.7M checkpoint | 0.00584 (max 0.02648, one seed Dlvl:5) |
| Hierarchical 2M-step GRU | 0.00370 |
| Flat gamma-0.999 GRU | 0.00240 |

**The long run.** `ppo-gru-hier-long` targets 300M steps as a resumable
systemd user service (`nbot-train.service`), currently ~122M at ~500 steps/s.
The dashboard is `nbot-dashboard.service` on `0.0.0.0:8082`. It resumes from
the newest checkpoint in `checkpoints/ppo-gru-hier-long/`. **Do not stop or
restart it unless the user asks**: it holds the GPU and is still producing
checkpoints. Code changes on disk do not affect the running process.

**Invariants.**
- No hand-coded gameplay rules. Learned decisions only; infrastructure
  (observation translation, action validity, experiment management) is fine.
- The submission stays NumPy-only and must pass `tests/test_submission_is_numpy.py`.
- The official 15-seed `val-dwa-law-fem` batch is the authority. Internal
  evals use different seeds and overestimate the official score by ~1.6x.
- Every promoted checkpoint needs an archived official eval JSON under
  `experiments/results/` and a row in `docs/experiment-log.md`.

## 1. What the evidence says

- The only changes that moved the official number were a longer discount
  horizon (gamma 0.999) and the learned option hierarchy. MoE, dense shaping, a
  10x no-op penalty, the action curriculum and exploration decay did not.
- Identical configs scored 0.00363 and 0.00123, so 15-seed means are noisy.
- The policy learns movement and exploration, then plateaus at depth 1-3.
  Post-fix diagnostics: ~65% no-op actions, option entropy ~1.47 of 2.08,
  frequent starvation deaths.
- Training rollouts have reached depth 7, but the official median is still 0.

## 2. Ground rules for experiments

1. State the hypothesis and the metric before running.
2. Compare against the current submission on the official batch; treat a mean
   difference below the seed-noise band as no result.
3. Keep run artifacts out of git (`runs/`, `checkpoints/` are ignored).
4. Update `docs/experiment-log.md` and `docs/technical-report.md` after every
   official eval, promoted or not.
5. Run `.venv/bin/pytest -q` and `.venv/bin/ruff check` before committing.
6. The workspace has been shared with another agent session before. Check
   `git status` and `git log` before committing; never reset or checkout over
   someone else's uncommitted files.

## 3. Ordered work

### Task A: factor the action space

**Why.** 121 flat actions mix movement, commands and text replies, and ~65% of
steps do nothing. A structured head should spend less probability on useless
actions and make short command -> argument sequences easier to learn.

**Design (default).** A hierarchical softmax over NLE's own structural action
groups, not over game semantics:
- Groups come from `nle.nethack.ACTIONS` class membership:
  `CompassDirection` (8), `CompassDirectionLonger` (8), `MiscDirection` (3),
  `MiscAction` (1), `Command` (85), `TextCharacters` (16). Assert the counts.
- In `training/model.py`, add a `FactorizedActionHead`:
  - `group_logits = Linear(hidden, 6)`.
  - `within_logits = Linear(hidden, 121)` masked to the chosen group.
  - Joint log-prob `log p(group) + log p(action | group)`; sampling is
    group-first, then within-group.
  - Keep the forbidden-action mask (QUIT/SAVE/SHELL) applied to both levels.
- Config: `factored_actions: bool = False` in `ModelConfig`.
- Mirror it exactly in `ascender/inference.py`; extend
  `tests/test_inference_parity.py` and `tests/test_model.py`.
- The PPO log-prob for the joint action is the sum; no other PPO changes.

**Experiment.** Same hierarchical gamma-999 config, 2M steps, `--factored-actions`.
Compare no-op fraction, mean depth and official mean against 0.00370.

**Promotion signal.** Official mean clearly above the 0.00370 hierarchical
baseline and a lower no-op fraction.

### Task B: option-critic v2 (learned termination + manager value)

**Why.** The hierarchy is the only architecture that helped, but options last a
fixed 16 steps and the manager has no value function of its own.

**Design.**
- Termination head `term_logits = Linear(hidden, 1)`; sample Bernoulli only
  after `min_option_length` steps (default 1) and force termination at
  `option_length` (keep it as a maximum).
- Manager value `V_hi = Linear(hidden, 1)` evaluated at option starts.
- Option segments in the rollout: store `option_start`, `option_end`,
  `termination_logprob`, and the option return
  `sum gamma^k r + gamma^len * V_hi(next start)`.
- Train the manager with option-level GAE (lambda over options) and PPO on the
  joint manager log-prob (option choice + termination events). Keep the
  low-level PPO unchanged.
- The current mean-of-step-advantages manager objective is the fallback if
  option-level GAE proves too fiddly.
- Tests: segments partition the rollout; termination respects min/max;
  NumPy/torch parity for termination logits.

**Experiment.** 2M steps from scratch, then a resume of the best checkpoint.

**Promotion signal.** Option entropy drops below uniform without collapsing,
option durations vary by situation, and the official mean improves.

### Task C: survival and auxiliary predictions

**Why.** Starvation kills several seeds per batch and the effective horizon is
short relative to an episode.

**Design.**
- Add optional aux heads on the latent: HP fraction, hunger state, and
  "death within H steps" (H = 100). They are predictions only; they never
  choose actions.
- CLI: `--aux-heads`; loss coefficient `--aux-head-coef` (start 0.05).
- Also run a config-only ablation: `gamma 0.9995`, `lambda 0.99`.

**Experiment.** One run per change, official eval on the best checkpoint.

**Promotion signal.** More turns per episode, fewer starvation deaths, and a
higher official mean.

### Task D: a lower-variance comparison signal

**Why.** 15 seeds cannot separate 0.0058 from 0.0068.

**Design.** `scripts/compare_checkpoints.py`: for each checkpoint, export into
a scratch submission copy and run `nethackers eval --objective random`
(32 seeds spanning identities). Report mean, median, max, depth and per-seed
outcomes. This is a secondary metric, not the headline, but it is much less
identity-specific.

**Use.** Decide between checkpoints (e.g. 56M vs 114M vs a future best) before
spending another 300M-step run.

### Task E: the next long run

Only after A-D have a winner. Reuse `scripts/train_service.sh` and the systemd
units: update the run name and flags there, keep checkpoint-every 10 updates,
eval every 250 updates with 15 episodes, and the `best_progress` gate. Promote
only on the official batch.

## 4. Suggested first session

1. Read the three docs and this plan.
2. Check `systemctl --user status nbot-train nbot-dashboard` and the latest
   checkpoint. Leave the run alone.
3. Implement Task A end to end, including NumPy parity.
4. Run the tests, commit.
5. Launch a 2M-step A/B run (GPU may be shared with the long run; expect
   lower throughput).
6. Official-eval the best checkpoint and record the result.

## 5. Stop conditions

- If a task's official eval is flat after two attempts, record it as a
  negative result and move to the next task.
- If the long run reaches 300M without beating the internal 0.0115 gate,
  that is evidence compute alone has saturated; prefer structural tasks.
- If action factorization and option-critic both fail, the next honest step is
  a much larger compute budget with multi-identity training, not another
  small architectural tweak.

## 6. Known operational notes

- Resume restores model, optimizer, step/update counters and `best_progress`,
  and shifts the training seed namespace (`run_id-r<steps>`).
- NLE reuses observation buffers; `select_obs` copies them. Do not revert that
  to views, or the score/turn delta features silently become zero.
- The dashboard reads TensorBoard event files and never writes to run dirs.

## 7. Progress after this round (2026-12-20)

Every item A-D has been attempted; E is pending.

| Task | State | Evidence |
|---|---|---|
| A action factorization | implemented, **negative** | official 0.00328 vs 0.00370 baseline; no-op fraction unchanged (~0.69) |
| B option-critic | implemented, **negative** | official 0.0; entropy collapsed to ~2.3 |
| C auxiliary heads | implemented, **neutral** | official 0.00349; heads learned (loss 0.32 -> 0.14) but the policy did not improve |
| C gamma/lambda ablation | run, **negative** | official 0.00103 with gamma 0.9995 / lambda 0.99 |
| D comparison script | implemented and used | `scripts/compare_checkpoints.py` on the 32-seed `random` objective: submission (56.3M) 0.00318 vs 114.7M checkpoint 0.00229, so the submission generalizes better |
| E next long run | pending | the previous long run was stopped at 155.7M steps |

Best results to beat: the long run's 56.3M checkpoint at **0.00677**
official (current submission). The best 2M-step run is the plain
hierarchical gamma-999 policy at 0.00370.

What this round established:

- No single-change variant (factored actions, option-critic, auxiliary
  heads, a longer horizon) beat the plain hierarchical gamma-999 policy.
  Gains have come only from training that config longer.
- The late no-op collapse and weak option commitment recur in every variant.
- Run-to-run variance is still larger than most effects. Use the archived
  official JSONs in `experiments/results/` and the random-objective comparison
  before promoting anything.

Recommended next step for E: do not launch another 300M-step run of a
losing variant. Either resume `ppo-gru-hier-long` from 155.7M steps (best
config, already trained), or spend the next long run on a structural change
with a plausible mechanism, such as an explicit visited-map memory or
multi-identity training.
