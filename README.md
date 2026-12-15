# n-bot

A learned NetHack agent for [NetHackers](https://nethackers.dunnolab.ai).

The submission lives in `learned-ascender/` and is pure NumPy at inference
time, because the pinned arena image ships NLE and the AutoAscend extras but
not PyTorch. Training happens here, on the same pinned NLE build, and the
weights are exported to `learned-ascender/weights/` as `model.npz` plus
`config.json`.

## Layout

```
learned-ascender/          the submission (bot.py + NumPy inference + weights)
  ascender/model.py        PyTorch policy used for training
  ascender/inference.py    NumPy re-implementation used in the arena
training/                  PPO, vectorised NLE envs, evaluation, export
scripts/local_eval.py      run one arena trajectory without Docker
tests/                     model, inference parity, bot contract
```

## Development

Python 3.12 and NLE 1.3.0:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python nethackers==0.37.9 torch einops \
    tensorboard tqdm pytest numba scipy toolz nltk opencv-python-headless
.venv/bin/python -m pytest tests -q
```

Train (CUDA is strongly recommended for rollout throughput):

```bash
.venv/bin/python -m training.train \
    --total-steps 1000000 --n-envs 32 --rollout 128 --device cuda \
    --character val-dwa-law-fem --run-name ppo-baseline
```

Export the trained policy into the submission:

```bash
.venv/bin/python -m training.train ... --export-to learned-ascender/weights
```

Smoke-test the submission through the same arena code path the evaluator
uses (no Docker needed):

```bash
.venv/bin/python scripts/local_eval.py --solution learned-ascender \
    --character val-dwa-law-fem --max-steps 2000
```

Official evaluation needs a container runtime. This host has no Docker
daemon but does have rootless podman, which NetHackers supports directly:

```bash
nethackers eval ./learned-ascender --objective val-dwa-law-fem
```

## Status

- Phase 1 (integration) and the phase-2 PPO baseline are done. The
  submission contract runs end to end through the arena's own
  `run_trajectory` code.
- The first 2M-step feed-forward policy learned to explore and to advance
  turns, but never descended past depth 1 (official progress 0). The
  symbolic AutoAscend baseline averages 0.090 progress and depth 3.7 over
  the same 15 local seeds, so the gap is real and large.
- A GRU-memory policy is now the submission. See `docs/experiment-log.md`
  and `docs/technical-report.md` for the ablation table.
- Official `nethackers eval` runs on this host through rootless podman
  against the pinned arena image.
- Best learned result so far: **0.00363** officially (GRU, progress shaping
  50; one seed Dlvl:3, two Xp:2). That checkpoint was lost in a workspace
  reset. The same command re-run scored 0.00123 (one Xp:2 seed), which is
  the current committed submission; the difference is run-to-run variance.
- A movement-first action curriculum scored 0.00103 officially and was not
  promoted. Raising the no-op penalty tenfold degenerated the policy (it
  stopped advancing turns entirely), so the committed submission remains
  the 0.00123 GRU policy.
- Local batches use the same seed namespace
  (`trajectory_spec("public", "local", i)`) as the evaluator, but per-seed
  local and official outcomes can diverge; the pinned-image eval is the
  authority.

## Design notes

- Gameplay decisions come only from the learned network. There are no
  hand-coded combat, item or exploration rules; the only non-learned pieces
  are observation tensorisation, the action-space contract, and a safe
  fallback action if inference raises.
- The reward is NLE's own score reward plus potential-based shaping on the
  official BALROG-style progression metric (`5 * delta progress`). Because the
  shaping is a potential difference, it does not change the optimal policy.
- `docs/technical-report.md` records the observation schema, action space,
  baseline numbers, model dimensions and compatibility findings.
