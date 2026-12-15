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
