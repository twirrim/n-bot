# NetHackers: Building a Learned NetHack Ascension Agent

## Instructions for the coding agent

### 1. Project objective

Build an autonomous NetHack-playing agent using machine learning, with the ultimate goal of achieving ascension: completing the game, retrieving the Amulet of Yendor, and escaping the dungeon successfully.

The agent must be developed using a predominantly or entirely learned decision-making architecture.

The preferred direction is a combination of:

- Hierarchical reinforcement learning.
- Mixture-of-experts (MoE) architectures.
- Recurrent neural networks or transformer-based state representations.
- Evolutionary selection and population-based experimentation.
- Self-supervised representation learning where useful.
- Long-horizon planning learned through interaction rather than hand-authored gameplay rules.

The goal is not merely to produce a bot that achieves a good score. It is to investigate whether a sufficiently capable learned system can discover the strategies, tactical behaviours, resource-management capabilities, and long-term planning required for ascension.

**Fundamental design constraint:**

Do not implement a conventional symbolic NetHack player disguised as a machine-learning system.

Gameplay decisions should be made by learned models. Avoid hand-coded rules such as:

- If health is below 20%, drink a healing potion.
- If an enemy is adjacent, attack.
- If hunger is high, eat food.
- If carrying a particular item, use it in a particular situation.
- Follow a fixed dungeon progression strategy.

These are examples of behaviours the agent should learn.

Code responsible for translating observations, maintaining tensor representations, enforcing interface contracts, managing experiments, and handling invalid actions is acceptable. This is infrastructure, not hand-coded gameplay intelligence.

### 2. Understand NetHackers before implementation

NetHackers is the evaluation, evolution, and publishing infrastructure for NetHack bots.

Official resources:

- Project: https://nethackers.dunnolab.ai
- Repository: https://github.com/dunnolab/nethackers
- Harness documentation: https://github.com/dunnolab/nethackers/blob/main/docs/harness.md
- Verification documentation: https://github.com/dunnolab/nethackers/blob/main/docs/verification.md

Do not assume that the package's built-in evolution strategy is the only way to develop an agent. NetHackers explicitly supports custom approaches to producing bots.

Read the current documentation and inspect the installed package before writing integration code. In particular, inspect:

- The bot contract.
- The arena implementation.
- The evaluation runner.
- The bundled AutoAscend implementation.
- The observation and action definitions.
- The verification and scoring mechanisms.

Use the actual installed version as the authority when documentation and implementation differ.

### 3. Installation and initial setup

NetHackers requires Python 3.11 or later.

Install using:

```bash
uv tool install nethackers
nethackers setup
nethackers doctor
```

Alternatively:

```bash
pip install nethackers
```

The setup process prepares the runtime, sandbox images, and required authentication.

Inspect the available commands:

```bash
nethackers --help
nethackers --version -o json
nethackers board
nethackers doctor
```

The board is useful for identifying strong existing solutions and understanding the current competitive landscape.

Use Docker or the supported container runtime for evaluation. Do not assume that a locally running game environment is equivalent to the official arena.

### 4. The bot contract

A NetHackers bot is a directory containing a `bot.py` file defining `make_agent()`.

The essential interface is:

```python
from collections.abc import Mapping
from typing import Any


class Bot:
    def reset(self, initial_observation: Mapping[str, Any]) -> None:
        """Initialize a new episode."""

    def act(self, observation: Mapping[str, Any]) -> int:
        """Return an index into nle.nethack.ACTIONS."""

    def close(self) -> None:
        """Optional resource cleanup."""


def make_agent() -> Bot:
    return Bot()
```

Important characteristics:

- Each episode gets a fresh process and agent instance.
- `reset()` receives the initial observation.
- `act()` receives the current observation and returns one discrete action index.
- Observations expose public NetHack Learning Environment keys as read-only arrays.
- The agent must not modify observation arrays.
- An agent instance does not survive between episodes.
- Shared scratch storage is available through `/tmp`, but persistent learning should happen outside evaluation, not through hidden episode-to-episode communication.

The bot must be able to operate without network access.

The primary artifact should be a self-contained model and inference implementation.

Next to `bot.py`, include `nethackers.solution.json`:

```json
{
  "schema": "nethackers.solution/v1",
  "name": "learned-ascender",
  "root": "learned_agent",
  "parents": [],
  "influences": [],
  "entrypoint": "bot.py"
}
```

The manifest is required for submission and evolution, although ordinary evaluation does not require it.

The interface is deliberately simple. Keep the neural architecture and training system behind it.

### 5. Evaluation mechanics

Start with one character identity and gradually expand coverage.

For example:

```bash
nethackers eval ./learned-agent \
    --objective val-dwa-law-fem
```

A character identity represents a particular combination of:

- Role
- Race
- Alignment
- Gender

There are 73 legal identities.

The evaluation system uses 15 published seeds per identity for public evaluation. Private evaluation uses previously unseen seeds.

The official arena has several important constraints:

- The arena is pinned to Linux AMD64.
- The environment is deterministic under its specified seed and architecture.
- Randomness and NumPy randomness are seeded per episode.
- Network access is disabled.
- An episode ends after one million actions or 10,000 actions without turn-counter progress.
- There are per-action, reset, and startup time limits.
- An invalid action, exception, or timeout results in a failed episode.

Do not tune exclusively against public seeds and mistake that for generalization.

Maintain three separate measurements:

1. Training performance.
2. Public evaluation performance.
3. Private verification performance.

The third is the most important evidence that the agent has learned something transferable.

A model that achieves a high public score but fails on unseen seeds has not solved the general problem.

### 6. Establish a baseline

Before implementing the learned agent, establish a reproducible baseline.

Use the bundled AutoAscend solution as a reference.

It is useful for:

- Understanding the expected level of performance.
- Inspecting the observation interface.
- Understanding successful NetHack strategies.
- Identifying difficult parts of the game.
- Comparing inference speed and robustness.
- Understanding the official scoring system.

Do not simply modify AutoAscend into a neural network wrapper.

Keep the baseline separate from the experimental agent.

A useful initial experiment is to run the baseline on the chosen objective, inspect its results, and record the performance of the proposed agent before training begins.

### 7. Proposed machine-learning architecture

The preferred initial architecture is a recurrent hierarchical MoE policy.

Avoid implementing an unnecessarily complicated architecture immediately. Build something measurable, then introduce additional components as evidence justifies them.

#### 7.1 Observation encoder

NetHack provides several useful observation modalities.

Investigate the available NLE observation keys and their shapes before deciding on the encoder.

Potential inputs include:

- Screen glyphs.
- Character and tile representations.
- Local map information.
- Player position.
- Player statistics.
- Inventory and equipment.
- Messages.
- Recent actions.
- Game status and dungeon progression.

Use separate encoders for substantially different modalities.

For example:

| Input | Potential encoder |
|---|---|
| Dungeon map | CNN |
| Glyph and tile representations | Embedding layers |
| Numeric statistics | MLP |
| Inventory | Embedding/attention |
| Messages | Token embedding and sequence encoder |
| Recent history | GRU or transformer |

Fuse the encoded representations into a common latent state.

The encoder should learn useful representations of the game rather than relying on manually assigned semantic categories.

#### 7.2 Recurrent memory

NetHack is partially observable.

A single observation does not necessarily contain everything the agent needs to know.

For example, the agent may need to remember:

- Previously explored areas.
- Encounters with dangerous monsters.
- Recent events.
- Changes in equipment.
- Previous failed attempts at a particular action.
- Strategic decisions made earlier.

Use a recurrent component such as a GRU or LSTM initially.

A transformer-based memory mechanism is also worth investigating, particularly if the recurrent implementation becomes a bottleneck.

The recurrent state must be reset between episodes.

#### 7.3 Mixture of experts

Implement a learned MoE policy.

The initial design should contain:

- A shared observation encoder.
- A learned gating network.
- Multiple specialist policy experts.
- A shared value estimator, at least initially.
- A mechanism for combining expert outputs.

The experts should not be assigned fixed semantic responsibilities.

Do not hard-code an expert as the combat expert, another as the exploration expert, and another as the inventory expert.

Instead, allow the gating network and training process to discover useful specializations.

Potential architectural experiments:

1. Top-1 routing.
2. Top-2 routing.
3. Soft mixture of expert outputs.
4. Sparse expert activation.
5. Shared recurrent memory with expert-specific policy heads.
6. Expert-specific recurrent memory.
7. Hierarchical gating, with a high-level gate selecting groups of experts and lower-level gates selecting individual experts.

Measure whether experts actually specialize.

Useful diagnostics include:

- Expert selection frequency.
- Expert selection conditioned on observation characteristics.
- Expert contribution to action selection.
- Expert performance when independently evaluated.
- Expert utilization across different character identities.

Watch for expert collapse, where one expert receives nearly all the traffic.

Use a learned load-balancing objective if necessary.

#### 7.4 Hierarchical reinforcement learning

NetHack requires decisions at different timescales.

A tactical action might involve fighting a monster. A strategic decision might involve deciding whether to continue exploring or leave a dungeon level.

A hierarchical policy is therefore worth investigating.

Suggested architecture:

**High-level policy**

Selects latent goals or behavioural modes over extended periods.

**Low-level policy**

Selects individual NetHack actions conditioned on the observation, recurrent state, and high-level context.

Initially, both policies should be trained end-to-end.

Investigate learned options, where the system learns:

- When an option begins.
- Which actions it produces.
- When it terminates.

Avoid manually defining the options.

The goal is to allow useful behavioural abstractions to emerge through training.

#### 7.5 Value estimation

Use a learned value function to estimate future expected returns.

Consider:

- State-value estimation.
- Advantage estimation.
- Multi-step return estimation.
- Auxiliary prediction tasks.

NetHack's long horizon makes value estimation particularly important.

Investigate auxiliary objectives that predict future state changes, resource consumption, dungeon progression, and other useful quantities.

These should remain learned predictive tasks, not manually coded gameplay decisions.

### 8. Reinforcement learning strategy

Start with an established RL algorithm rather than implementing the entire training process from scratch.

Recommended starting point:

**Recurrent PPO with an MoE policy.**

PPO is a reasonable starting point because it is relatively straightforward to implement, debug, and evaluate.

Once the basic system works, investigate:

- IMPALA with V-trace.
- R2D2-style recurrent value learning.
- Actor-critic methods with learned hierarchical policies.
- Population-based training.
- Evolutionary optimization of network configurations.
- Model-based reinforcement learning.

The system should support distributed rollouts eventually.

NetHack episodes can be long, so training throughput and experience utilization will matter.

Consider reward design carefully.

Start by understanding the reward and scoring information available from NLE and NetHackers.

Do not assume that maximizing the official score is equivalent to maximizing ascension probability.

Track multiple outcomes:

- Survival.
- Dungeon progression.
- Resource management.
- Major objective completion.
- Successful ascension.
- Catastrophic failure.
- Generalization to unseen seeds.

Use reward shaping cautiously. Any auxiliary reward should be documented, and final performance must be measured against actual ascension outcomes.

### 9. Learning without hand-coded gameplay rules

The following distinction is important.

Acceptable:

- Neural observation encoders.
- Learned attention mechanisms.
- Learned routing.
- Learned hierarchical policies.
- Recurrent memory.
- Learned value functions.
- Learned world models.
- Learned action distributions.
- Learned representations of inventory and dungeon state.

Not acceptable as the primary decision mechanism:

- Manually written combat rules.
- Hard-coded item usage policies.
- Manually defined dungeon progression.
- Scripted escape strategies.
- Hand-authored monster threat tables.
- Rule-based expert selection.

The model may use the formal action definitions provided by NLE. It does not need to invent invalid game commands.

Likewise, the model may use observation metadata and structured tensors without requiring every input to be represented as raw pixels.

The objective is learned intelligence, not artificial blindness.

### 10. Python libraries

Prefer established libraries wherever possible. Do not reinvent mature infrastructure without a compelling reason.

#### Core requirements

| Library | Purpose | Priority |
|---|---|---|
| PyTorch | Neural network implementation and training | Essential |
| NumPy | Numerical operations and observation handling | Essential |
| Gymnasium | Environment interface and wrappers | Essential |
| NetHack Learning Environment (`nle`) | NetHack interaction and observation definitions | Essential |
| NetHackers | Evaluation and publishing | Essential |

#### Reinforcement learning

| Library | Purpose | Recommendation |
|---|---|---|
| TorchRL | RL components, collectors, replay buffers and training utilities | Strongly recommended |
| Tianshou | RL algorithms and experimentation | Worth investigating |
| Ray RLlib | Distributed RL training | Consider for scaling |
| Stable-Baselines3 | Baseline algorithms | Useful, but custom MoE integration may require substantial work |
| sb3-contrib | Recurrent PPO and related extensions | Useful for initial baselines |

Do not use a framework simply because it has a convenient PPO implementation. The architecture must support the recurrent and hierarchical components properly.

#### Neural architectures

| Library | Purpose |
|---|---|
| PyTorch | Custom MoE, recurrent and attention architectures |
| einops | Readable tensor transformations |
| Hugging Face Transformers | Transformer components where useful |
| FlashAttention | Efficient attention for sufficiently large models |
| torch.compile | PyTorch graph compilation and optimization |

Most of the architecture should be implemented directly in PyTorch.

A custom MoE implementation is likely preferable to trying to force a generic transformer library into the design.

#### Distributed training and experimentation

| Library | Purpose |
|---|---|
| Ray | Distributed workers and orchestration |
| Hydra | Configuration management |
| OmegaConf | Configuration composition |
| MLflow | Experiment tracking and model artifacts |
| Weights & Biases | Training metrics and visualization |
| TensorBoard | Training diagnostics |
| Optuna | Hyperparameter optimization |

Choose one primary experiment-tracking system rather than adopting all of them.

#### Data and model management

| Library | Purpose |
|---|---|
| h5py | Large structured training datasets |
| Zarr | Chunked, potentially distributed observation storage |
| safetensors | Model weight storage |
| PyArrow | Structured trajectory datasets |
| msgpack | Efficient serialization where appropriate |

Avoid storing every raw observation indefinitely. Establish a trajectory retention and sampling strategy.

#### Performance

| Library | Purpose |
|---|---|
| NVIDIA CUDA | GPU acceleration |
| Triton | Custom GPU kernels, if profiling justifies them |
| torch.profiler | Training and inference profiling |
| psutil | Resource monitoring |

Do not prematurely optimize. Establish a correct, reproducible implementation first.

### 11. Suggested project structure

Keep the training system separate from the NetHackers inference adapter.

Suggested layout:

```text
learned-ascender/
├── bot.py
├── nethackers.solution.json
├── pyproject.toml
├── README.md
│
├── agent/
│   ├── model.py
│   ├── encoder.py
│   ├── recurrent.py
│   ├── moe.py
│   ├── hierarchy.py
│   ├── policy.py
│   ├── value.py
│   └── inference.py
│
├── training/
│   ├── trainer.py
│   ├── ppo.py
│   ├── rollout.py
│   ├── collector.py
│   ├── replay.py
│   └── evaluation.py
│
├── environments/
│   ├── nle_env.py
│   ├── wrappers.py
│   └── observations.py
│
├── experiments/
│   ├── configs/
│   └── results/
│
├── checkpoints/
│
└── tests/
    ├── test_observations.py
    ├── test_policy.py
    ├── test_recurrent.py
    ├── test_moe.py
    └── test_bot_contract.py
```

The precise structure can evolve. Avoid creating abstractions that have no demonstrated purpose.

The inference adapter must be able to load the trained model and implement the NetHackers bot contract without importing the training infrastructure.

### 12. Experimental development plan

Develop incrementally.

**Phase 1 — Integration**

- Install NetHackers and establish a working evaluation.
- Inspect NLE observations and actions.
- Build a minimal neural policy.
- Verify that it can complete episodes without interface errors.
- Establish a reproducible baseline.

**Phase 2 — Basic learning**

- Implement PPO.
- Train on a single character identity.
- Establish reliable rollout collection.
- Track training returns and episode outcomes.
- Evaluate regularly against public seeds.

**Phase 3 — Memory**

- Introduce recurrent state.
- Compare feed-forward and recurrent policies.
- Measure the impact on exploration and long-term behaviour.

**Phase 4 — MoE**

- Introduce multiple policy experts.
- Implement learned routing.
- Monitor expert utilization.
- Compare against a parameter-matched single-policy baseline.

**Phase 5 — Hierarchy**

- Introduce a learned high-level policy.
- Experiment with latent goals and learned options.
- Measure whether hierarchical behaviour improves long-horizon performance.

**Phase 6 — Generalization**

- Expand across character identities.
- Investigate multi-task learning.
- Test transfer between roles and races.
- Use held-out seeds and eventually private verification.

**Phase 7 — Ascension**

- Optimize actual ascension probability.
- Investigate population-based training and evolutionary selection.
- Retain multiple competitive architectures.
- Test robustness across identities and unseen seeds.

Do not skip phases simply because a more sophisticated architecture sounds attractive.

Each phase should produce measurable evidence that the new capability is useful.

### 13. Evaluation and experiment management

Maintain an experiment database.

For each candidate, record:

- Model architecture and configuration.
- Parameter count.
- Training steps.
- Training seeds.
- Character identity.
- Evaluation seeds.
- Mean and median score.
- Dungeon depth.
- Survival duration.
- Ascension outcome.
- Failure category.
- Inference time.
- Checkpoint identifier.
- Parent model and experiment lineage.

Maintain multiple model populations rather than only one best-performing checkpoint.

For example:

- Best overall.
- Best ascension candidate.
- Best generalizing candidate.
- Best candidate per character identity.
- Most promising experimental architecture.

This helps avoid prematurely converging on a model that performs well on a narrow distribution.

Use NetHackers as the authoritative external evaluation and registration system. Keep internal training metrics separate from official results.

### 14. Evolutionary experimentation

NetHackers already has an evolutionary harness based on MAP-Elites.

Understand its design before implementing an independent evolutionary system.

Its existing approach maintains elites across character identities and allows useful candidates to survive even when they are not the strongest overall.

This is particularly interesting for a multi-task learned agent.

Investigate combining:

- PPO-based gradient learning.
- Population-based training.
- MAP-Elites.
- Architecture search.
- Learned expert configurations.
- Cross-population transfer.

Do not assume that evolutionary search should replace gradient-based learning.

A promising approach is to evolve populations of independently trained neural agents, retaining diversity across different performance characteristics.

Eventually, investigate whether expert modules can be exchanged or combined between populations.

Be careful about combining experts trained against incompatible latent representations. Weight averaging or module transplantation is not automatically meaningful.

### 15. Important engineering constraints

The official evaluation environment is not your training environment.

Keep these separate.

The final inference implementation must:

- Run offline.
- Respect the bot contract.
- Load all required model weights locally.
- Avoid network access.
- Stay within the evaluation time limits.
- Handle episode resets correctly.
- Handle inference failures safely.
- Be compatible with the pinned arena environment.

Verify dependency compatibility against the actual arena image before committing to an architecture.

In particular, do not assume that a training dependency such as Ray, Transformers, or a large GPU runtime will be available inside the evaluator.

Keep the final inference dependency footprint as small as practical.

Use `ruff format` to ensure consistent code formatting.

Git commits should be made regularly at appropriate intervals.

Regular implementation progress updates should be made to the user

### 16. Immediate tasks

Do not begin by implementing the complete proposed architecture.

First:

1. Inspect the current NetHackers source and documentation.
2. Install and validate the package.
3. Run an evaluation of the bundled AutoAscend baseline.
4. Inspect the NLE observation space and action definitions.
5. Determine which observations are useful for a learned policy.
6. Build a minimal PyTorch-based bot implementing the contract.
7. Verify it through NetHackers.
8. Establish a minimal PPO training loop.

Produce a short technical report before moving to the next architectural stage.

The report should explain the actual observation schema, available actions, environment constraints, initial baseline results, proposed model dimensions, and any dependency or compatibility issues.

### 17. Research philosophy

The primary objective is to discover what a learned system can achieve, not to reproduce human NetHack expertise through an elaborate collection of rules.

Prefer:

- Learning over scripting.
- Measured improvements over architectural speculation.
- Reproducibility over anecdotal successes.
- Generalization over public-seed optimization.
- Diversity over premature convergence.
- Actual ascension over proxy metrics.

It is acceptable for early versions to be terrible.

It is acceptable for experiments to fail.

It is not acceptable to mistake a complicated architecture for evidence of intelligence.

The ultimate research question is:

**Can a sufficiently trained, hierarchical, mixture-of-experts reinforcement-learning system independently discover and execute the behaviours necessary to ascend NetHack?**

Build the infrastructure to answer that question empirically.
