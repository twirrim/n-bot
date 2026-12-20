# Technical report: learned NetHack agent

Status after phase 1 (integration) and the start of phase 2 (basic learning).
Everything below was measured on this machine with NLE 1.3.0 and NetHackers
0.37.9.

## 1. Observation schema

The arena exposes these keys (`nethackers.arena.environment.PUBLIC_OBSERVATION_KEYS`),
all read-only NumPy arrays:

| Key | Shape | dtype | Meaning |
|---|---|---|---|
| `glyphs` | (21, 79) | int16 | dungeon map as NLE glyph ids (0..5976) |
| `chars` | (21, 79) | uint8 | printable character per cell |
| `colors` | (21, 79) | uint8 | colour per cell |
| `specials` | (21, 79) | uint8 | special-map overlays |
| `blstats` | (27,) | int64 | bottom line: x, y, Str, Dex, Con, Int, Wis, Cha, score, HP, max HP, depth, gold, energy, AC, XP level, XP, time, hunger, condition, alignment, ... |
| `message` | (256,) | uint8 | top message line, NUL padded |
| `inv_glyphs` | (55,) | int16 | inventory glyphs; 5976 marks an empty slot |
| `inv_strs` | (55, 80) | uint8 | inventory descriptions |
| `inv_letters` | (55,) | uint8 | inventory letters |
| `inv_oclasses` | (55,) | uint8 | inventory object classes |
| `tty_chars` | (24, 80) | uint8 | full terminal |
| `tty_colors` | (24, 80) | int8 | terminal colours |
| `tty_cursor` | (2,) | uint8 | cursor row, column |
| `misc` | (3,) | int32 | auxiliary counters |

The first encoder uses `glyphs`, `blstats`, `inv_glyphs`, `inv_letters`,
`inv_oclasses`, `message`, `tty_cursor` and `misc`. `chars`/`colors` are
redundant with `glyphs`; `inv_strs` needs a text encoder; `tty_*` is the full
screen and is a later experiment. `misc[0]` is 1 while a command prompt is
pending (for example after EAT), so the model can see that it is inside a
menu without a hand-written rule.

## 2. Action space

`nle.nethack.ACTIONS` has **121** entries: 8 compass moves, 8 long-range
moves, up/down/wait, MORE, 85 command keys (eat, quaff, read, zap, wield,
wear, cast, pray, ...), and 16 text characters used to answer prompts
(item letters, digits, `y`/`n`, ESC). A command that opens a prompt consumes
a following action, so the policy learns short action sequences.

## 3. Arena constraints

- Pinned `linux/amd64` image; no network; read-only root; one core and
  32 processes per concurrent episode; about 1 GiB per episode.
- 120 s per `act()`, per `reset()` and for startup; 1,000,000 steps or
  10,000 steps without a turn of progress ends an episode.
- Invalid action, exception or timeout zeroes that episode.
- Score is the best BALROG-style progression value reached: depth, XP level,
  quest home levels, Astral Plane, ascension. Depth 2 is worth 0.0154 and
  depth 3 0.0175; the metric is strongly non-linear near the endgame.
- NLE's own step reward is the score delta plus a -0.01 time penalty for steps
  that do not advance the turn counter. Training adds potential-based
  progress shaping and (optionally) a count-based exploration bonus.

## 4. Baseline: bundled AutoAscend

AutoAscend is the 2021 NetHack Challenge winner and ships inside NetHackers.
When this baseline was measured there was no container runtime on the host, so
it ran through the same `nethackers.arena.trajectory.run_trajectory` code the
evaluator uses, in this project's NLE 1.3.0 environment. Rootless podman was
installed later; official `nethackers eval` now works against the pinned arena
image (section 8).

| Run | Steps | Turns | Depth | Progress | Milestone | Outcome |
|---|---|---|---|---|---|---|
| seed 0, val-dwa-law-fem | 2,000 | 2,011 | 1 | 0.0208 | Xp:3 | survived the slice |
| seed 0, val-dwa-law-fem | 20,010 | 17,105 | 1 | 0.0369 | Xp:6 | killed by a homunculus (50 s) |

Those slices are a reference point, not an official score. The full 15-seed
batch has since been run officially on the pinned arena image (rootless
podman, `nethackers eval autoascend --objective val-dwa-law-fem`): **mean
progress 0.1122**, median 0.117, max 0.2548, mean depth 4.33 (max 11), mean
27,410 turns, and all 15 episodes completed. That supersedes the earlier
local 0.0904 figure and is the number every learned policy below should be
compared against.

## 5. Model

`AscenderNet` is a shared modality encoder followed by a GRU core and a
mixture-of-experts policy head:

- Map: glyph embedding (16) -> Conv2d 16/32/32 with 3x3 kernels and 2x2
  pooling -> linear 128.
- Inventory: glyph/letter/oclass embeddings concatenated, masked mean over
  occupied slots -> linear 64.
- Message: byte embedding (16), mean and max pooling -> linear 32.
- Stats: `asinh(blstats/8)` -> LayerNorm -> linear 64.
- Cursor (2), misc (3), previous action embedding (8), previous score delta (1),
  previous turn delta (1).
- Fusion -> linear 256.
- Optional GRU cell (256) with hidden state reset at every episode end.
- Optional hierarchy (Phase 5): a high-level head (256 -> 8 option logits)
  picks an option every 16 steps from the GRU state; the option embedding
  (32) is concatenated to the GRU input (288) and both levels are trained with
  PPO, the manager using the mean advantage of the steps its option produced.
- MoE gate over E experts; each expert is 256 -> 256 -> 121; top-k routing
  with a Switch-style load-balancing auxiliary loss.
- Shared value head 256 -> 128 -> 1.

| Variant | Parameters |
|---|---|
| feed-forward, 1 expert | 816,817 |
| GRU, 1 expert | 1,211,569 |
| feed-forward, 4 experts top-2 | 1,108,255 |
| GRU, 4 experts top-2 | 1,503,007 |
| GRU, 8 hierarchical options | 1,238,457 |

## 6. Learning setup

- PPO, 32 vectorised NLE envs, 128-step rollouts, 4 epochs, minibatch of 4
  envs, gamma 0.995, GAE lambda 0.95, clip 0.2, entropy 0.01, value 0.5,
  learning rate 3e-4, gradient norm 0.5.
- Reward: `sign(r) * log1p(|r|)` from NLE plus `5 * delta progress`, where
  progress is the official progression metric. Potential-based, so it does not
  change the optimal policy.
- Rollouts are slices of ongoing episodes; the value at the slice boundary is
  bootstrapped.
- Throughput on one RTX 3050: about 1,300 env steps/s (CUDA), about 190/s on
  CPU.
- Later runs use gamma 0.999 instead of 0.995, which extends the value
  target's horizon from ~200 to ~1,000 steps. The hierarchical run uses
  16-step options and a high-level PPO coefficient of 0.5.

## 7. Compatibility findings

The pinned arena image is `nethackers` plus the `nle` and `autoascend` extras
(see the image's Dockerfile and `pyproject.toml`). That means NLE 1.3.0,
NumPy, numba, OpenCV < 5, SciPy, NLTK, toolz and the NetHackers runtime are
available; **PyTorch, einops and safetensors are not**. The submission therefore
carries a NumPy re-implementation of the forward pass and loads `model.npz`
with plain NumPy. A parity test compares the PyTorch and NumPy outputs
(logits, value and recurrent state) within 1e-3.

## 8. Initial results

The symbolic baseline over the 15 public-style seeds (local harness) reached a
mean progress of 0.0904 (median 0.117, max 0.179) and mean depth 3.73. The
first learned policy (feed-forward, 2M PPO steps with a turn-delta input, an
exploration bonus and a no-op penalty) reached eval progress 0.0 and depth 1
at every evaluation. It did learn behaviour: the exploration reward rose from
0 to about 3.3 per 128-step rollout, entropy fell from 4.7 to 2.3, and the
fraction of turn-advancing actions rose sharply. It never descended a level or
gained an experience level.

A likely reason descent is so hard: when the player stands on the stairs, the
map glyph at that cell is the player, not the stairs. The agent has to
remember where the stairs were. That motivated the recurrent ablation, but
the GRU policy (2M transitions, same settings) also stayed at progress 0 and
depth 1 at every evaluation. Memory alone did not produce descent; the next
question is whether the exploration reward is crowding out progress (the
bonus resets on death, which can reward dying) or whether the action space is
too large to discover the descend sequence. See `docs/experiment-log.md` for
the full table.

Official evaluation runs through rootless podman on the pinned arena image.
A mid-training GRU snapshot (409k steps) scored mean progress 0.00123 over the
15 val-dwa-law-fem seeds (1 of 15 episodes reached Xp:2, the rest died on
depth 1; 3 of 15 starved). The GRU checkpoint at 1.64M steps scored 0.00205:
2 of 15 seeds descended to depth 2, 4 starved, and the rest were killed on
depth 1. That was the first learned descent; the feed-forward policy never
left depth 1.

A stronger progress potential (shaping 50 instead of 5) gave the best learned
policy: **0.00363 officially**. One seed reached Dlvl:3 and two more reached
Xp:2. Its training rollouts reached depth 6 at least once, so the policy can
chain several descents. That model was lost in a workspace reset (the weights
were not committed yet); the identical command re-run scored 0.00123
officially, with one Xp:2 seed. The gap between the two runs is variance at
this capability level, not a config difference. The same weights scored
0.00103 in a local 15-seed batch, so per-seed local and official outcomes can
diverge; the pinned-image eval is the authority.

Annealing the exploration bonus to zero over the first half of a resumed run
did not improve on this: all three evals were still at progress 0 before the
run crashed on a workspace reset. A movement-first action curriculum learned to
reach depth 5 in training rollouts and scored 0.00103 officially, no better
than the submission. Raising the no-op penalty tenfold was worse: the policy
collapsed to actions that never advance the turn counter (no-op fraction 1.0,
turns/step 0.0), so it was not promoted.

Extending the discount horizon (gamma 0.999 instead of 0.995, so the value
target spans ~1,000 steps instead of ~200) gave the best official learned score
since the lost 0.00363 run: **0.00240 mean** (max 0.01848), with one seed
reaching Dlvl:3 and one Xp:2. It was also the only run with non-zero internal
evals (0.0037 at two of four checkpoints). The final policy again collapsed to
no-op actions, so the checkpoint with the best internal eval (819k steps) was
exported rather than the last one; that is now the submission. This supports
the long-horizon credit-assignment hypothesis, but the absolute score is still
far below the 0.1122 symbolic baseline. Pushing the horizon further (gamma
0.9995 and lambda 0.99) was worse: 0.00103 officially, with entropy staying
near 3.85 instead of sharpening. Gamma 0.999 / lambda 0.95 remains the best
tested horizon.

Mixture-of-experts did not help at this scale: 4 experts with top-2 routing
(gamma 0.999, otherwise identical) scored 0 at all four internal evals, peaked
at depth 3 in training and mean depth 1.10, and its expert entropy stayed at
1.34 against a maximum of ln 4 = 1.386. The routing stayed near-uniform --
load balancing worked, but no specialisation emerged, so the extra 292k
parameters bought nothing measurable.

A dense depth/XP term on the shaping potential was also no better: max depth
3, mean depth peak 1.16, zero at all four internal evals, and the same late
no-op collapse. It was meant to fix the flat gradient on Dlvl:1 (the official
metric is 0 until the first milestone), but the training reward rose while the
evaluated behaviour did not change. Across the shaping, curriculum, no-op,
gamma, MoE and dense-potential runs, only the gamma change produced a non-zero
internal eval.

The learned hierarchy (Phase 5) did best: 8 options of 16 steps, the manager
choosing from the GRU state and the worker conditioned on the option
embedding, scored **0.00370 officially** (max 0.01848; 3/15 seeds reached Xp:2,
one Dlvl:2). Its training mean depth peaked at 1.59, the highest of any run.
Option entropy stayed at 1.84 against a maximum of ln 8 = 2.08 (minimum 0.88),
so the manager commits only weakly, but it is not ignoring the options either.
Factoring the action distribution over NLE's structural action groups
(hierarchical softmax: group, then action within the group) did not help at
2M steps: official mean 0.00328 against 0.00370 for the unfactored
hierarchical baseline, with the no-op fraction unchanged (~0.69) and option
entropy slightly higher (1.80). The mechanism it was meant to fix did not
move, so it was recorded as a negative result rather than re-tuned.

Option-critic v2 (learned termination, a manager value head and
option-level GAE) was worse: **0.0 officially**, every seed dead on Dlvl:1,
with the policy entropy falling to ~2.3. The manager objective appears to
have destabilised the shared recurrent policy rather than improving it.

Auxiliary survival heads (HP fraction, hunger, death within 100 steps,
coefficient 0.05) were neutral: **0.00349 officially** against 0.00370 for the
plain hierarchy, with 1 seed at Dlvl:2 and 2 at Xp:2. The heads themselves
learned (their loss fell from 0.32 to 0.14), so the failure is not that the
auxiliary task was unlearnable; it simply did not improve the policy at this
scale.

That was the submission until the long run below.

The resumable long run of the same hierarchical configuration (300M step
target, systemd service) improved it further: the 56.3M-step checkpoint
scored **0.00677 officially** (max 0.01848; 4/15 seeds reached Dlvl:2, 3
Xp:2), with an internal 15-episode eval of 0.01086 at the same checkpoint.
The run is now the submission. It also exposed a training bug: NLE reuses
its observation buffers, so the uncopied views in `select_obs` made every
score and turn delta zero, deadening the `prev_reward`/`prev_turn` inputs
during training while inference computed them correctly. Fixed at 93.26M
steps and the run resumed; later checkpoints train under the same input
distribution as the arena. It is still ~16x below the 0.1122 symbolic
baseline.

Overall, the learned policy reliably acquires exploration and movement, and
occasionally descends two or three levels, but it does not yet survive or
progress reliably. The measured bottlenecks are exploration/credit assignment
over long sparse sequences, survival (no eating or retreat), and the small
number of transitions relative to NetHack's horizon. Plausible next steps are
learned option termination, auxiliary predictive losses or RND-style
curiosity, and substantially more training compute per candidate.

## 9. Next stages

1. Phase 3: compare the GRU against the feed-forward baseline on the same
   step budget.
2. Phase 4: compare 4-expert top-2 MoE against a parameter-matched dense
   policy and track expert utilisation.
3. Phase 5 v2: learned option termination (option-critic) and a
   high-level value function; the fixed-length v1 is the current best.
4. Phase 6: train across identities and evaluate on held-out seeds.
