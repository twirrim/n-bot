import bot as submission
import numpy as np
from ascender.config import ModelConfig

from training.export import export
from training.model import AscenderNet


def make_weights(tmp_path) -> None:
    model = AscenderNet(ModelConfig(recurrent=True, n_experts=2, top_k=1, hidden=32))
    export(model, model.cfg, tmp_path)


def observation() -> dict:
    return {
        "glyphs": np.zeros((21, 79), np.int16),
        "blstats": np.zeros(27, np.int64),
        "inv_glyphs": np.full(55, 5976, np.int16),
        "inv_letters": np.zeros(55, np.uint8),
        "inv_oclasses": np.zeros(55, np.uint8),
        "message": np.zeros(256, np.uint8),
        "tty_cursor": np.zeros(2, np.uint8),
        "misc": np.zeros(3, np.int32),
    }


def test_act_returns_valid_index(tmp_path) -> None:
    make_weights(tmp_path)
    agent = submission.Bot(tmp_path)
    obs = observation()
    agent.reset(obs)
    action = agent.act(obs)
    assert isinstance(action, int)
    assert 0 <= action < 121
    agent.close()


def test_missing_keys_are_tolerated(tmp_path) -> None:
    make_weights(tmp_path)
    agent = submission.Bot(tmp_path)
    agent.reset({})
    assert 0 <= agent.act({}) < 121


def test_observation_is_not_mutated(tmp_path) -> None:
    make_weights(tmp_path)
    agent = submission.Bot(tmp_path)
    obs = observation()
    before = {key: value.copy() for key, value in obs.items()}
    for value in obs.values():
        value.setflags(write=False)
    agent.reset(obs)
    agent.act(obs)
    for key, value in obs.items():
        assert np.array_equal(value, before[key])
