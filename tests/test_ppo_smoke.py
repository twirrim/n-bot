import numpy as np
import torch
from ascender.config import ModelConfig

from training.envs import VecNetHack
from training.model import AscenderNet
from training.ppo import collect, death_within, option_gae, ppo_update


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


def test_option_critic_rollout_and_update_are_finite() -> None:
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
                option_critic=True,
            )
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        rollout, _carry, stats = collect(model, vec, 8, torch.device("cpu"))
        assert rollout.termination is not None
        assert rollout.manager_values is not None
        assert 0.0 <= stats["termination_rate"] <= 1.0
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
        assert "manager_value_loss" in metrics
    finally:
        vec.close()


def test_aux_heads_rollout_and_update_are_finite() -> None:
    vec = VecNetHack(2, "val-dwa-law-fem", secret="test", run_id="test")
    try:
        model = AscenderNet(ModelConfig(hidden=32, value_hidden=16, aux_heads=True))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        rollout, _carry, _stats = collect(model, vec, 8, torch.device("cpu"))
        assert rollout.hp_frac is not None
        assert rollout.hunger is not None
        assert rollout.death_soon is not None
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
        assert "aux_head_loss" in metrics
    finally:
        vec.close()


def test_map_memory_rollout_and_update_are_finite() -> None:
    vec = VecNetHack(2, "val-dwa-law-fem", secret="test", run_id="test")
    try:
        model = AscenderNet(ModelConfig(hidden=32, value_hidden=16, map_memory=True))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        rollout, carry, _stats = collect(model, vec, 8, torch.device("cpu"))
        assert rollout.obs["mem_glyph"].shape == (8, 2, 21, 21)
        assert rollout.obs["mem_visited"].dtype == np.uint8
        assert carry.memory is not None and len(carry.memory) == 2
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


def test_death_within_labels():
    dones = np.zeros((10, 1), np.float32)
    dones[5] = 1.0
    labels = death_within(dones, 3)
    assert labels[3:6].all()
    assert not labels[:3].any()
    assert not labels[6:].any()


def test_option_gae_fills_only_starts() -> None:
    steps = 8
    rewards = np.ones((steps, 1), np.float32)
    dones = np.zeros((steps, 1), np.float32)
    starts = np.zeros((steps, 1), np.float32)
    starts[[0, 4]] = 1.0
    manager_values = np.zeros((steps, 1), np.float32)
    manager_values[0] = 0.5
    manager_values[4] = 0.7
    adv, ret = option_gae(
        rewards, dones, starts, manager_values, np.zeros(1, np.float32), 0.99, 0.95
    )
    assert np.isfinite(adv).all() and np.isfinite(ret).all()
    assert (adv[[1, 2, 3, 5, 6, 7]] == 0).all()
    assert np.isclose(ret[0, 0], adv[0, 0] + 0.5)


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
