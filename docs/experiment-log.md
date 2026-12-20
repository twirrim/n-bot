# Experiment log

Numbers are local runs on this machine (NLE 1.3.0) unless a row says it is an
official `nethackers eval` on the pinned image.

| id | agent | config | steps | eval progress | eval depth | notes |
|---|---|---|---|---|---|---|
| baseline-autoascend | AutoAscend | symbolic, val-dwa-law-fem, seeds 0-14 | 15 episodes | 0.0904 mean (median 0.117, max 0.179) | 3.73 mean | local harness; 21,587 turns mean; best seed reached depth 4 / Xp:9 |
| baseline-autoascend-official | AutoAscend | official `nethackers eval` via podman, pinned arena image, val-dwa-law-fem | 15 episodes | **0.1122 mean** (median 0.117, max 0.2548) | 4.33 mean (max 11) | all 15 completed; 27,410 turns mean; the authority for baseline comparisons |
| ppo-baseline | AscenderNet | feed-forward, 1 expert, 32 envs, CUDA | ~400k (stopped) | 0.0000 | 1 | deterministic policy collapsed to repeating move-east; no action mask |
| ppo-masked | AscenderNet | same, QUIT/SAVE/SHELL masked | 409,600 (stopped) | 0.0000 | 1 | deterministic eval: 1000 steps, 1 turn -- policy locked onto no-op actions |
| ppo-explore | AscenderNet | + turn-delta feature, exploration bonus 0.05, no-op penalty 0.01, sampled eval | 2,000,000 (complete) | 0.0000 at every eval | 1 | exploration reward rose to ~3.3/rollout and entropy fell 4.7 -> 2.3, but no descent and no XP level gained; episodes ended by death |
| ppo-gru-snapshot | AscenderNet | ppo-explore + GRU memory, checkpoint at 409,600 steps | official `nethackers eval` (podman), val-dwa-law-fem, 15 seeds | 0.00123 mean | 1 | first official score; 1/15 reached Xp:2, 3/15 starved, rest killed on depth 1 |
| ppo-gru | AscenderNet | ppo-explore + GRU memory | 2,000,000 (complete) | 0.0000 at every eval | 1 | same as feed-forward in eval, but the exported policy did descend once (see next row); last eval at 1.64M |
| ppo-gru-batch | exported NumPy bot | GRU checkpoint (1.64M), 15 official-namespace seeds, 2000 steps | 15 episodes | 0.00103 mean, 0.01539 max | 1.07 | seed 11 reached Dlvl:2 (0.01539); the other 14 stayed on depth 1; local, not the pinned image |
| ppo-gru-official | exported NumPy bot | `nethackers eval` via podman, pinned arena image, val-dwa-law-fem | 15 episodes | 0.00205 mean | 1.13 | 2/15 reached Dlvl:2 (trajectories 6 and 11), 4 starved, the rest died on depth 1 |
| ppo-gru-shaping50 | exported NumPy bot | GRU + progress shaping 50; official `nethackers eval` via podman | 2,000,000 trained; 15 episodes evaluated | 0.00363 mean (0.01848 max) | 1.20 | best learned policy so far: trajectory 6 reached Dlvl:3, trajectories 1 and 7 reached Xp:2; training rollouts reached depth 6 |
| ppo-gru-shaping50-rerun | exported NumPy bot | same command, after the weights were lost to a workspace reset | 2,000,000 trained; 15 episodes evaluated | 0.00123 mean (0.01848 max) | 1 | same config, one Xp:2 seed; shows that scores at this capability level vary substantially between runs. Superseded by ppo-gru-gamma999. |
| ppo-gru-curriculum | exported NumPy bot | shaping 50, movement-only actions for the first half, then the full set; official eval | 2,000,000 trained; 15 episodes evaluated | 0.00103 mean (0.01539 max) | 1.07 | training rollouts reached depth 5, but only one eval seed descended; no better than the submission, so not promoted |
| ppo-gru-noop01 | AscenderNet | resumed from shaping50 with the no-op penalty raised from 0.01 to 0.1 | 2,000,000 (complete) | 0.0000 at every eval | 1 | degenerate: no-op fraction reached 1.0 and turns/step 0.0 with entropy 1.8; the larger penalty destabilised the policy; not promoted |
| ppo-gru-gamma999 | exported NumPy bot | gamma 0.999 instead of 0.995, otherwise shaping50 from scratch; official eval of the 819k checkpoint | 2,000,000 trained; 15 episodes evaluated | **0.00240 mean** (0.01848 max) | 1.13 | best official learned score since the lost 0.00363 run: one seed reached Dlvl:3, one Xp:2. The final policy collapsed to no-ops (no-op fraction 1.0), so the best internally evaluated checkpoint was exported. Superseded by ppo-gru-hier-gamma999. |
| ppo-gru-moe4-gamma999 | AscenderNet | gamma 0.999 plus 4 experts with top-2 routing, shaping 50 | 2,000,000 (complete) | 0.0000 at every eval | 1 | no benefit: training max depth 3, mean depth peak 1.10, expert entropy 1.34 (max ln 4 = 1.386) so the experts never specialised, aux loss ~2.06 (near-uniform routing); not promoted |
| ppo-gru-dense-gamma999 | AscenderNet | gamma 0.999 plus a linear depth/XP term on the shaping potential | 2,000,000 (complete) | 0.0000 at every eval | 1 | no improvement: max depth 3, mean depth peak 1.16, final no-op fraction 1.0; the dense potential changes the training reward but not the evaluated depth-1 behaviour |
| ppo-gru-hier-factored | exported NumPy bot | hierarchical gamma-999 plus a hierarchical softmax over NLE's structural action groups; official eval of the 1.64M checkpoint | 2,000,000 trained; 15 episodes evaluated | 0.00328 mean (0.01848 max) | 1.13 (max 2) | no gain over the 0.00370 hierarchical baseline. The mechanism did not move either: no-op fraction ~0.69 (baseline ~0.65-0.72), option entropy 1.80 (baseline lower), training max depth 3 vs 4. Not promoted. |
| ppo-gru-hier-oc | exported NumPy bot | option-critic v2: learned termination, manager value head and option-level GAE on top of the hierarchical gamma-999 policy; official eval of the 409k checkpoint | 2,000,000 trained; 15 episodes evaluated | 0.0 mean | 1 | worse: every seed died on depth 1 (3 starved); internal evals peaked at 0.0010. Entropy fell to ~2.3, so the manager objective appears to have destabilised the policy. Not promoted. |
| ppo-gru-hier-aux | exported NumPy bot | hierarchy + auxiliary HP/hunger/death-within-100 heads (coefficient 0.05); official eval of the 1.64M checkpoint | 2,000,000 trained; 15 episodes evaluated | 0.00349 mean (0.01848 max) | 1.07 (max 2) | no gain over the 0.00370 hierarchy: 1 seed reached Dlvl:2, 2 Xp:2, 2 starved. The heads learned (auxiliary loss 0.32 -> 0.14) but the policy did not improve, so the auxiliary signal is not the bottleneck. Not promoted. |
| ppo-gru-hier-g9995-l99 | exported NumPy bot | gamma 0.9995 and lambda 0.99, a longer horizon than the 0.999/0.95 runs; official eval of the 1.228M checkpoint | 2,000,000 trained; 15 episodes evaluated | 0.00103 mean (0.01539 max) | 1.07 (max 2) | worse than gamma 0.999: one seed reached Dlvl:2, 3 starved, and entropy stayed high (~3.85) instead of sharpening. gamma 0.999 / lambda 0.95 is the best horizon tested. Not promoted. |
| ppo-gru-hier-gamma999 | exported NumPy bot | Phase 5: 8 learned options, 16 steps each, option embedding 32, high-level PPO coefficient 0.5; otherwise gamma 0.999 + shaping 50; official eval of the 1.64M checkpoint | 2,000,000 trained; 15 episodes evaluated | **0.00370 mean** (0.01848 max) | 1.07 (max 2) | best official learned score recorded: 3/15 seeds reached Xp:2. Training mean depth peaked at 1.59, the highest of any run, and option entropy sat at 1.84 of ln 8 = 2.08 (min 0.88), so the manager commits only weakly. Superseded by ppo-gru-hier-long. |
| ppo-gru-hier-long | exported NumPy bot | the same hierarchical config, 300M-step target as a resumable systemd service; official eval of the 56.3M checkpoint | 93M+ trained so far; 15 episodes evaluated | **0.00677 mean** (0.01848 max) | 1.20 (max 2) | best official learned score: 4/15 seeds reached Dlvl:2, 3 Xp:2. Internal 15-episode eval peaked at 0.01086 at this checkpoint. An observation-aliasing bug (score/turn deltas always zero during training) was found and fixed at 93.26M, after which the run resumed. New submission. The later 114.7M checkpoint (internal 0.01150) scored 0.00584 officially (max 0.02648; one seed reached Dlvl:5, one Xp:4): a better tail but a lower mean, so the 56.3M weights stayed in the submission. |
| ppo-gru-decay | AscenderNet | resumed from shaping50, exploration bonus decayed to 0 over the first half | 1.7M before crash | 0.0000 at 409k, 819k and 1.64M evals | 1 | no improvement; the run died on a workspace reset |

## Observations

- A random or weakly trained policy rarely leaves depth 1. The official
  progress metric is 0 until depth 2 or XP 2, so early eval is almost binary.
- Deterministic argmax evaluation can lock into a single action loop; the
  submission samples from the policy (the arena seeds `numpy.random`, so this
  is replayable).
- AutoAscend also died on depth 1 on this seed, so depth is the hard part,
  not the interface.
- Official seeds are `trajectory_spec("public", "local", i)`. Local batches
  use the same namespace; the pinned-image eval is still the authority.
- The GRU policy is the first learned policy to descend (2/15 official
  seeds reached Dlvl:2), but it dies on most seeds shortly after.
- 4/15 official episodes ended in starvation: the policy never eats. More
  generally it has no survival pressure, because the per-episode exploration
  count resets on death, which can make dying and restarting attractive.
  Annealing the exploration bonus is the cheapest test of that hypothesis.
- The action space is 121 commands, so a descend requires both navigating to
  a remembered stair cell and choosing `>` there. That is a long, sparse
  sequence for PPO; the recurrent ablation helped but did not solve it.
- On the 32-seed `random` objective the 56.3M submission averaged 0.00318
  (mean depth 1.09) against 0.00229 (1.03) for the 114.7M checkpoint. The
  checkpoint with the higher official val-dwa score also generalizes better,
  so the submission choice is consistent across both metrics.

## Next experiments (priority order)

1. `ppo-gru-shaping50` (best so far, 0.00363 official). Re-run it to
   regenerate the weights, then try shaping 100 and the action curriculum.
2. Exploration-decay run: same model, bonus annealed to zero over the first
   half of training.
3. If descent remains rare: action-space curriculum (movement + `>` first,
   then the full command set), documented as a curriculum rather than a
   decision rule.
4. MoE comparison once a single-expert policy descends reliably.
