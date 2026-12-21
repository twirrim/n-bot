import torch
from ascender.config import FORBIDDEN_ACTIONS, ModelConfig
from helpers import random_obs

from training.model import AscenderNet


def test_forward_shapes() -> None:
    for recurrent in (False, True):
        for experts, top_k in ((1, 1), (4, 2)):
            cfg = ModelConfig(recurrent=recurrent, n_experts=experts, top_k=top_k)
            model = AscenderNet(cfg)
            obs = random_obs()
            hidden = model.initial_hidden(3, torch.device("cpu"))
            out = model.forward_step(
                obs,
                torch.zeros(3, dtype=torch.long),
                torch.zeros(3),
                torch.zeros(3),
                hidden,
            )
            assert out.logits.shape == (3, cfg.n_actions)
            assert out.value.shape == (3,)
            assert torch.isfinite(out.logits).all()
            assert torch.allclose(out.gate_probs.sum(-1), torch.ones(3))
            if recurrent:
                assert out.hidden.shape == (3, cfg.hidden)


def test_hierarchical_forward_shapes() -> None:
    cfg = ModelConfig(
        recurrent=True,
        hidden=32,
        hierarchical=True,
        n_options=8,
        option_length=4,
        option_emb=8,
    )
    model = AscenderNet(cfg)
    hidden = model.initial_hidden(3, torch.device("cpu"))
    option = torch.tensor([0, 1, 2])
    out = model.forward_step(
        random_obs(),
        torch.zeros(3, dtype=torch.long),
        torch.zeros(3),
        torch.zeros(3),
        hidden,
        option,
    )
    assert out.logits.shape == (3, cfg.n_actions)
    assert out.hidden.shape == (3, cfg.hidden)
    assert model.high_logits(out.hidden).shape == (3, cfg.n_options)


def test_action_groups_cover_the_pinned_action_table() -> None:
    from collections import Counter

    from ascender.config import action_groups

    groups, n_groups = action_groups()
    assert len(groups) == 121
    assert n_groups == 6
    # direction, longer direction, misc direction, misc action, command, text
    assert Counter(groups) == {0: 8, 1: 8, 2: 3, 3: 1, 4: 85, 5: 16}


def test_factored_forward_shapes() -> None:
    cfg = ModelConfig(recurrent=True, hidden=64, factored_actions=True)
    model = AscenderNet(cfg)
    hidden = model.initial_hidden(3, torch.device("cpu"))
    out = model.forward_step(
        random_obs(),
        torch.zeros(3, dtype=torch.long),
        torch.zeros(3),
        torch.zeros(3),
        hidden,
    )
    assert out.logits.shape == (3, cfg.n_actions)
    assert torch.isfinite(out.logits).all()
    for index in FORBIDDEN_ACTIONS:
        assert (out.logits[:, index] <= -1e8).all()


def test_option_critic_forward_shapes() -> None:
    cfg = ModelConfig(
        recurrent=True,
        hidden=32,
        hierarchical=True,
        n_options=4,
        option_length=4,
        option_emb=8,
        option_critic=True,
    )
    model = AscenderNet(cfg)
    hidden = model.initial_hidden(2, torch.device("cpu"))
    out = model.forward_step(
        random_obs(2),
        torch.zeros(2, dtype=torch.long),
        torch.zeros(2),
        torch.zeros(2),
        hidden,
        torch.tensor([0, 1]),
    )
    assert model.termination_logits(out.hidden).shape == (2,)
    assert model.manager_value_estimate(out.hidden).shape == (2,)


def test_map_memory_forward_shapes() -> None:
    cfg = ModelConfig(recurrent=True, hidden=32, map_memory=True)
    model = AscenderNet(cfg)
    hidden = model.initial_hidden(3, torch.device("cpu"))
    out = model.forward_step(
        random_obs(3, memory=True),
        torch.zeros(3, dtype=torch.long),
        torch.zeros(3),
        torch.zeros(3),
        hidden,
    )
    assert out.logits.shape == (3, cfg.n_actions)
    assert torch.isfinite(out.logits).all()


def test_aux_head_shapes() -> None:
    cfg = ModelConfig(recurrent=True, hidden=32, aux_heads=True)
    model = AscenderNet(cfg)
    hidden = model.initial_hidden(3, torch.device("cpu"))
    out = model.forward_step(
        random_obs(),
        torch.zeros(3, dtype=torch.long),
        torch.zeros(3),
        torch.zeros(3),
        hidden,
    )
    hp, hunger, death = model.aux_outputs(out.hidden)
    assert hp.shape == (3,)
    assert hunger.shape == (3,)
    assert death.shape == (3,)


def test_hierarchical_needs_recurrence() -> None:
    import pytest

    with pytest.raises(ValueError):
        AscenderNet(ModelConfig(recurrent=False, hierarchical=True))


def test_forbidden_actions_are_masked() -> None:
    model = AscenderNet(ModelConfig(recurrent=False))
    out = model.forward_step(
        random_obs(),
        torch.zeros(3, dtype=torch.long),
        torch.zeros(3),
        torch.zeros(3),
        None,
    )
    for index in FORBIDDEN_ACTIONS:
        assert (out.logits[:, index] <= -1e8).all()


def test_forbidden_action_names_match_pinned_nle() -> None:
    import nle.nethack as nh

    assert {nh.ACTIONS[i].name for i in FORBIDDEN_ACTIONS} == {"QUIT", "SAVE", "SHELL"}
