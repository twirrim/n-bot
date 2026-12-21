import numpy as np
import torch
from ascender.config import ModelConfig
from ascender.inference import NumpyPolicy
from helpers import random_obs

from training.export import export
from training.model import AscenderNet


def test_numpy_matches_torch(tmp_path) -> None:
    cfg = ModelConfig(recurrent=True, n_experts=4, top_k=2, hidden=64)
    model = AscenderNet(cfg)
    model.eval()
    obs = random_obs(1)
    prev_action = torch.tensor([7])
    prev_reward = torch.tensor([0.3])
    hidden = model.initial_hidden(1, torch.device("cpu"))
    with torch.no_grad():
        out = model.forward_step(
            obs, prev_action, prev_reward, torch.tensor([0.5]), hidden
        )

    export(model, cfg, tmp_path)
    policy = NumpyPolicy.load(tmp_path)
    np_obs = {key: value.numpy()[0] for key, value in obs.items()}
    logits, value, np_hidden = policy.forward(
        np_obs, 7, 0.3, 0.5, policy.initial_hidden()
    )

    assert np.allclose(logits, out.logits[0].numpy(), atol=1e-3)
    assert np.allclose(value, out.value[0].item(), atol=1e-3)
    assert np.allclose(np_hidden, out.hidden.numpy(), atol=1e-3)


def test_numpy_matches_torch_hierarchical(tmp_path) -> None:
    cfg = ModelConfig(
        recurrent=True,
        n_experts=1,
        top_k=1,
        hidden=64,
        hierarchical=True,
        n_options=4,
        option_length=3,
        option_emb=8,
    )
    model = AscenderNet(cfg)
    model.eval()
    obs = random_obs(1)
    hidden = model.initial_hidden(1, torch.device("cpu"))
    option = torch.tensor([2])
    with torch.no_grad():
        out = model.forward_step(
            obs,
            torch.tensor([7]),
            torch.tensor([0.3]),
            torch.tensor([0.5]),
            hidden,
            option,
        )
        high = model.high_logits(hidden)

    export(model, cfg, tmp_path)
    policy = NumpyPolicy.load(tmp_path)
    np_obs = {key: value.numpy()[0] for key, value in obs.items()}
    np_hidden = policy.initial_hidden()
    logits, value, out_hidden = policy.forward(np_obs, 7, 0.3, 0.5, np_hidden, 2)

    assert np.allclose(logits, out.logits[0].numpy(), atol=1e-3)
    assert np.allclose(value, out.value[0].item(), atol=1e-3)
    assert np.allclose(out_hidden, out.hidden.numpy(), atol=1e-3)
    assert np.allclose(policy.high_logits(np_hidden), high[0].numpy(), atol=1e-3)


def test_numpy_matches_torch_factored_hierarchical(tmp_path) -> None:
    cfg = ModelConfig(
        recurrent=True,
        n_experts=1,
        top_k=1,
        hidden=64,
        hierarchical=True,
        n_options=4,
        option_length=3,
        option_emb=8,
        factored_actions=True,
    )
    model = AscenderNet(cfg)
    model.eval()
    obs = random_obs(1)
    hidden = model.initial_hidden(1, torch.device("cpu"))
    with torch.no_grad():
        out = model.forward_step(
            obs,
            torch.tensor([7]),
            torch.tensor([0.3]),
            torch.tensor([0.5]),
            hidden,
            torch.tensor([1]),
        )

    export(model, cfg, tmp_path)
    policy = NumpyPolicy.load(tmp_path)
    np_obs = {key: value.numpy()[0] for key, value in obs.items()}
    logits, value, np_hidden = policy.forward(
        np_obs, 7, 0.3, 0.5, policy.initial_hidden(), 1
    )

    assert np.allclose(logits, out.logits[0].numpy(), atol=1e-3)
    assert np.allclose(value, out.value[0].item(), atol=1e-3)
    assert np.allclose(np_hidden, out.hidden.numpy(), atol=1e-3)


def test_numpy_matches_torch_option_critic(tmp_path) -> None:
    cfg = ModelConfig(
        recurrent=True,
        n_experts=1,
        top_k=1,
        hidden=64,
        hierarchical=True,
        n_options=4,
        option_length=3,
        option_emb=8,
        option_critic=True,
        min_option_length=1,
    )
    model = AscenderNet(cfg)
    model.eval()
    obs = random_obs(1)
    hidden = model.initial_hidden(1, torch.device("cpu"))
    with torch.no_grad():
        out = model.forward_step(
            obs,
            torch.tensor([7]),
            torch.tensor([0.3]),
            torch.tensor([0.5]),
            hidden,
            torch.tensor([1]),
        )
        termination = model.termination_logits(out.hidden)

    export(model, cfg, tmp_path)
    policy = NumpyPolicy.load(tmp_path)
    np_obs = {key: value.numpy()[0] for key, value in obs.items()}
    logits, value, np_hidden = policy.forward(
        np_obs, 7, 0.3, 0.5, policy.initial_hidden(), 1
    )

    assert np.allclose(logits, out.logits[0].numpy(), atol=1e-3)
    assert np.allclose(value, out.value[0].item(), atol=1e-3)
    assert np.allclose(np_hidden, out.hidden.numpy(), atol=1e-3)
    assert np.allclose(
        policy.termination_logits(np_hidden), termination[0].item(), atol=1e-3
    )


def test_numpy_matches_torch_map_memory(tmp_path) -> None:
    cfg = ModelConfig(recurrent=True, n_experts=1, top_k=1, hidden=64, map_memory=True)
    model = AscenderNet(cfg)
    model.eval()
    obs = random_obs(1, memory=True)
    hidden = model.initial_hidden(1, torch.device("cpu"))
    with torch.no_grad():
        out = model.forward_step(
            obs,
            torch.tensor([7]),
            torch.tensor([0.3]),
            torch.tensor([0.5]),
            hidden,
        )

    export(model, cfg, tmp_path)
    policy = NumpyPolicy.load(tmp_path)
    np_obs = {key: value.numpy()[0] for key, value in obs.items()}
    logits, value, np_hidden = policy.forward(
        np_obs,
        7,
        0.3,
        0.5,
        policy.initial_hidden(),
        None,
        obs["mem_glyph"].numpy()[0],
        obs["mem_visited"].numpy()[0],
    )

    assert np.allclose(logits, out.logits[0].numpy(), atol=1e-3)
    assert np.allclose(value, out.value[0].item(), atol=1e-3)
    assert np.allclose(np_hidden, out.hidden.numpy(), atol=1e-3)


def test_numpy_matches_torch_feedforward(tmp_path) -> None:
    cfg = ModelConfig(recurrent=False, n_experts=1, top_k=1, hidden=64)
    model = AscenderNet(cfg)
    model.eval()
    obs = random_obs(1)
    with torch.no_grad():
        out = model.forward_step(
            obs, torch.tensor([0]), torch.tensor([0.0]), torch.tensor([0.0]), None
        )

    export(model, cfg, tmp_path)
    policy = NumpyPolicy.load(tmp_path)
    np_obs = {key: value.numpy()[0] for key, value in obs.items()}
    logits, value, np_hidden = policy.forward(np_obs, 0, 0.0, 0.0, None)

    assert np_hidden is None
    assert np.allclose(logits, out.logits[0].numpy(), atol=1e-3)
    assert np.allclose(value, out.value[0].item(), atol=1e-3)
