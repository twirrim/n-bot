# Evaluation results

Raw `nethackers eval` output (pinned arena image, objective
`val-dwa-law-fem`, 15 seeds), kept so the numbers in the docs can be
re-derived instead of trusted.

| File | Solution |
|---|---|
| `autoascend_val-dwa-law-fem.json` | bundled AutoAscend baseline |
| `ppo-gru-shaping50_2m_val-dwa-law-fem.json` | GRU policy, shaping 50, 2M steps |
| `ppo-gru-curriculum_2m_val-dwa-law-fem.json` | GRU policy, movement-first action curriculum, 2M steps |

Each file is the JSON `Evidence` record written by `nethackers eval -o json`:
per-trajectory status, progress, depth, turns, milestone and cause of death.
