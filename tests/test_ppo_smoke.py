import numpy as np
import torch
from ascender.config import ModelConfig

from training.envs import VecNetHack
from training.model import AscenderNet
from training.ppo import collect, ppo_update


def test_hierarchical_rollout_and_update_are_finite() -> None:
    vec = VecNetHack(2, "val-dwa-law-fem", secret="test", run_id="test")
    try:
        model = AscenderNet(
            ModelConfig(
                hidden=32,
                value_hidden=16,
                hierarchical=True,
                n_options=4,
                option_length=4,
                option_emb=8,
            )
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        rollout, carry, _stats = collect(model, vec, 8, torch.device("cpu"))
        assert rollout.option is not None
        assert rollout.option_start[0].all()  # a fresh option at the rollout start
        assert carry.option_step is not None
        metrics = ppo_update(
            model,
            optimizer,
            rollout,
            device=torch.device("cpu"),
            epochs=1,
            minibatch_envs=1,
            rng=np.random.default_rng(0),
        )
        assert all(np.isfinite(value) for value in metrics.values())
        assert "high_policy_loss" in metrics
    finally:
        vec.close()


def test_rollout_and_update_are_finite() -> None:
    vec = VecNetHack(2, "val-dwa-law-fem", secret="test", run_id="test")
    try:
        model = AscenderNet(ModelConfig(hidden=32, value_hidden=16))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        rollout, carry, stats = collect(model, vec, 8, torch.device("cpu"))
        assert rollout.actions.shape == (8, 2)
        assert carry.obs and np.isfinite(stats["rollout_reward"])
        metrics = ppo_update(
            model,
            optimizer,
            rollout,
            device=torch.device("cpu"),
            epochs=1,
            minibatch_envs=1,
            rng=np.random.default_rng(0),
        )
        assert all(np.isfinite(value) for value in metrics.values())
    finally:
        vec.close()
