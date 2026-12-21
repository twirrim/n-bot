"""NumPy-only inference for the learned policy.

The arena image installs NLE, NumPy and the AutoAscend extras -- not PyTorch.
So the trained weights are exported to model.npz and this module re-implements
the exact forward pass with NumPy. Keep it in lockstep with model.py; the
parity test compares both on random observations.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import (
    ACTION_VOCAB,
    EMPTY_INV_GLYPH,
    GLYPH_VOCAB,
    MAP_COLS,
    MAP_ROWS,
    MESSAGE_SIZE,
    STATS_SIZE,
    ModelConfig,
    action_groups,
    allowed_actions,
)
from .memory import MapMemory

_ALLOWED = np.array(allowed_actions(), dtype=bool)


def _linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    return x @ w.T + b


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _layer_norm(
    x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    mean = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def _conv2d(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    # Nine shifted 1x1 contractions: much lighter than materialising the full
    # sliding-window tensor for these small maps.
    _, _, h, wd = x.shape
    out_channels = w.shape[0]
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    out = np.zeros((x.shape[0], out_channels, h, wd), dtype=np.float32)
    for ky in range(3):
        for kx in range(3):
            patch = xp[:, :, ky : ky + h, kx : kx + wd]
            out += np.tensordot(patch, w[:, :, ky, kx], axes=([1], [1])).transpose(
                0, 3, 1, 2
            )
    return out + b[None, :, None, None]


def _max_pool2(x: np.ndarray) -> np.ndarray:
    _, c, h, w = x.shape
    h2, w2 = h // 2, w // 2
    x = x[:, :, : h2 * 2, : w2 * 2]
    return x.reshape(1, c, h2, 2, w2, 2).max(axis=(3, 5))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max(-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))


def _masked_log_softmax(
    x: np.ndarray, group_ids: tuple[int, ...], n_groups: int
) -> np.ndarray:
    out = np.empty_like(x)
    ids = np.asarray(group_ids)
    for group in range(n_groups):
        mask = ids == group
        out[..., mask] = _log_softmax(x[..., mask])
    return out


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class NumpyPolicy:
    def __init__(self, params: dict[str, np.ndarray], cfg: ModelConfig) -> None:
        self.p = params
        self.cfg = cfg
        self.option = 0
        self.option_step = 0
        self.group_ids, self.n_groups = action_groups()
        self.memory = MapMemory(cfg.memory_crop) if cfg.map_memory else None

    @classmethod
    def load(cls, root: str | Path) -> NumpyPolicy:
        root = Path(root)
        with np.load(root / "model.npz") as archive:
            params = {key: archive[key] for key in archive.files}
        cfg = ModelConfig.from_dict(json.loads((root / "config.json").read_text()))
        return cls(params, cfg)

    def initial_hidden(self) -> np.ndarray | None:
        if not self.cfg.recurrent:
            return None
        return np.zeros((1, self.cfg.hidden), dtype=np.float32)

    def reset(self) -> None:
        self.option = 0
        self.option_step = 0
        if self.memory is not None:
            self.memory.reset()

    def high_logits(self, hidden: np.ndarray) -> np.ndarray:
        return _linear(hidden, self.p["high_policy.weight"], self.p["high_policy.bias"])

    def termination_logits(self, hidden: np.ndarray) -> np.ndarray:
        return _linear(
            hidden, self.p["termination_head.weight"], self.p["termination_head.bias"]
        )[..., 0]

    def _encode(
        self,
        obs: dict[str, np.ndarray],
        prev_action: int,
        prev_reward: float,
        prev_turn: float,
        mem_glyph: np.ndarray | None = None,
        mem_visited: np.ndarray | None = None,
    ):
        p = self.p
        glyphs = np.clip(obs["glyphs"].astype(np.int64), 0, GLYPH_VOCAB - 1)[None]
        x = p["encoder.glyph_emb.weight"][glyphs].transpose(0, 3, 1, 2)
        x = _relu(
            _conv2d(x, p["encoder.map_conv.0.weight"], p["encoder.map_conv.0.bias"])
        )
        x = _max_pool2(x)
        x = _relu(
            _conv2d(x, p["encoder.map_conv.3.weight"], p["encoder.map_conv.3.bias"])
        )
        x = _max_pool2(x)
        x = _relu(
            _conv2d(x, p["encoder.map_conv.6.weight"], p["encoder.map_conv.6.bias"])
        )
        map_feat = _relu(
            _linear(
                x.reshape(1, -1), p["encoder.map_fc.weight"], p["encoder.map_fc.bias"]
            )
        )

        inv_glyphs = np.clip(obs["inv_glyphs"].astype(np.int64), 0, GLYPH_VOCAB - 1)
        inv_letters = np.clip(obs["inv_letters"].astype(np.int64), 0, 127)
        inv_oclasses = np.clip(obs["inv_oclasses"].astype(np.int64), 0, 31)
        mask = (inv_glyphs != EMPTY_INV_GLYPH).astype(np.float32)[:, None]
        inv = np.concatenate(
            [
                p["encoder.inv_glyph_emb.weight"][inv_glyphs],
                p["encoder.inv_letter_emb.weight"][inv_letters],
                p["encoder.inv_oclass_emb.weight"][inv_oclasses],
            ],
            axis=-1,
        )
        inv = (inv * mask).sum(0) / max(mask.sum(), 1.0)
        inv_feat = _relu(
            _linear(inv, p["encoder.inv_fc.weight"], p["encoder.inv_fc.bias"])
        )

        message = np.clip(obs["message"].astype(np.int64), 0, MESSAGE_SIZE - 1)
        msg_mask = (message != 0).astype(np.float32)[:, None]
        emb = p["encoder.msg_emb.weight"][message]
        msg_mean = (emb * msg_mask).sum(0) / max(msg_mask.sum(), 1.0)
        msg_max = emb.max(0) * float(msg_mask.sum() > 0)
        msg_feat = _relu(
            _linear(
                np.concatenate([msg_mean, msg_max]),
                p["encoder.msg_fc.weight"],
                p["encoder.msg_fc.bias"],
            )
        )

        stats = np.arcsinh(obs["blstats"].astype(np.float32) / 8.0)
        stats = _layer_norm(
            stats, p["encoder.stats_norm.weight"], p["encoder.stats_norm.bias"]
        )
        stats_feat = _relu(
            _linear(stats, p["encoder.stats_fc.weight"], p["encoder.stats_fc.bias"])
        )

        cursor = obs["tty_cursor"].astype(np.float32) / np.array(
            [24.0, 80.0], np.float32
        )
        misc = np.arcsinh(obs["misc"].astype(np.float32) / 8.0)
        action_feat = p["encoder.prev_action_emb.weight"][
            min(prev_action, ACTION_VOCAB - 1)
        ]
        reward_feat = np.array([np.arcsinh(prev_reward / 8.0)], dtype=np.float32)
        turn_feat = np.array([prev_turn], dtype=np.float32)

        parts = [
            map_feat,
            inv_feat[None],
            msg_feat[None],
            stats_feat[None],
            cursor[None],
            misc[None],
            action_feat[None],
            reward_feat[None],
            turn_feat[None],
        ]
        if self.cfg.map_memory:
            mem = p["encoder.memory.glyph_emb.weight"][
                np.clip(np.asarray(mem_glyph, np.int64), 0, GLYPH_VOCAB - 1)
            ]
            mem = np.concatenate(
                [mem, np.asarray(mem_visited, np.float32)[..., None]], axis=-1
            ).transpose(2, 0, 1)[None]
            mem = _relu(
                _conv2d(
                    mem,
                    p["encoder.memory.conv.0.weight"],
                    p["encoder.memory.conv.0.bias"],
                )
            )
            mem = _max_pool2(mem)
            mem = _relu(
                _conv2d(
                    mem,
                    p["encoder.memory.conv.3.weight"],
                    p["encoder.memory.conv.3.bias"],
                )
            )
            mem = _max_pool2(mem)
            mem_feat = _relu(
                _linear(
                    mem.reshape(1, -1),
                    p["encoder.memory.fc.weight"],
                    p["encoder.memory.fc.bias"],
                )
            )
            parts.append(mem_feat)
        fused = np.concatenate(parts, axis=-1)
        return _relu(_linear(fused, p["encoder.proj.weight"], p["encoder.proj.bias"]))

    def _gru(self, x: np.ndarray, h: np.ndarray) -> np.ndarray:
        p = self.p
        gi = _linear(x, p["gru.weight_ih"], p["gru.bias_ih"])
        gh = _linear(h, p["gru.weight_hh"], p["gru.bias_hh"])
        i_r, i_z, i_n = np.split(gi, 3, axis=-1)
        h_r, h_z, h_n = np.split(gh, 3, axis=-1)
        r = _sigmoid(i_r + h_r)
        z = _sigmoid(i_z + h_z)
        n = np.tanh(i_n + r * h_n)
        return (1.0 - z) * n + z * h

    def forward(
        self,
        obs: dict[str, np.ndarray],
        prev_action: int,
        prev_reward: float,
        prev_turn: float,
        hidden: np.ndarray | None,
        option: int | None = None,
        mem_glyph: np.ndarray | None = None,
        mem_visited: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        p = self.p
        latent = self._encode(
            obs, prev_action, prev_reward, prev_turn, mem_glyph, mem_visited
        )
        if self.cfg.recurrent:
            if self.cfg.hierarchical:
                if option is None:
                    raise ValueError("hierarchical policy requires an option")
                latent = np.concatenate(
                    [latent, p["option_emb.weight"][option][None]], axis=-1
                )
            hidden = self._gru(
                latent, hidden if hidden is not None else self.initial_hidden()
            )
            latent = hidden

        gate = _softmax(_linear(latent, p["moe.gate.weight"], p["moe.gate.bias"]))
        k = min(self.cfg.top_k, self.cfg.n_experts)
        top = np.argsort(-gate[0])[:k]
        weights = gate[0, top] / gate[0, top].sum()
        logits = np.zeros(self.cfg.n_actions, dtype=np.float32)
        for idx, weight in zip(top, weights):
            expert = (
                p[f"moe.experts.{idx}.0.weight"] @ latent[0]
                + p[f"moe.experts.{idx}.0.bias"]
            )
            expert = _relu(expert)
            logits += weight * (
                p[f"moe.experts.{idx}.2.weight"] @ expert
                + p[f"moe.experts.{idx}.2.bias"]
            )
        if self.cfg.factored_actions:
            group_logp = _log_softmax(
                _linear(latent, p["group_head.weight"], p["group_head.bias"])
            )[0]
            within = _masked_log_softmax(logits, self.group_ids, self.n_groups)
            logits = group_logp[np.asarray(self.group_ids)] + within
        logits[~_ALLOWED[: len(logits)]] = -1e9
        value_hidden = _relu(_linear(latent, p["value.0.weight"], p["value.0.bias"]))
        value = _linear(value_hidden, p["value.2.weight"], p["value.2.bias"])
        return logits, value[0, 0], hidden

    def act(
        self,
        obs: dict[str, np.ndarray],
        prev_action: int,
        prev_reward: float,
        prev_turn: float,
        hidden: np.ndarray | None,
        *,
        deterministic: bool = True,
        rng: np.random.Generator | None = None,
    ) -> tuple[int, np.ndarray | None]:
        rng = rng if rng is not None else np.random
        if self.cfg.hierarchical and self.option_step == 0:
            high = self.high_logits(
                hidden if hidden is not None else self.initial_hidden()
            )
            if deterministic:
                self.option = int(np.argmax(high[0]))
            else:
                self.option = int(rng.choice(high.shape[-1], p=_softmax(high)[0]))
        mem_glyph = mem_visited = None
        if self.memory is not None:
            self.memory.update(obs["glyphs"], obs["blstats"])
            mem_glyph, mem_visited = self.memory.crop(obs["blstats"])
        logits, _, hidden = self.forward(
            obs,
            prev_action,
            prev_reward,
            prev_turn,
            hidden,
            self.option if self.cfg.hierarchical else None,
            mem_glyph,
            mem_visited,
        )
        if deterministic:
            action = int(np.argmax(logits))
        else:
            probs = _softmax(logits)
            # np.random is seeded by the arena per episode, so sampling is
            # replayable; a private Generator would not be.
            action = int(rng.choice(len(probs), p=probs))
        if self.cfg.hierarchical:
            self.option_step += 1
            if (
                self.cfg.option_critic
                and self.cfg.min_option_length
                <= self.option_step
                < self.cfg.option_length
            ):
                stop_prob = _sigmoid(float(self.termination_logits(hidden)[0]))
                stop = stop_prob > 0.5 if deterministic else rng.random() < stop_prob
                if stop:
                    self.option_step = 0
            if self.option_step >= self.cfg.option_length:
                self.option_step = 0
        return action, hidden


def normalize_observation(obs: dict) -> dict[str, np.ndarray]:
    """Copy an arena observation into plain writable arrays of known shapes."""

    def get(key: str, shape: tuple[int, ...], dtype) -> np.ndarray:
        value = obs.get(key)
        if value is None:
            return np.zeros(shape, dtype=dtype)
        return np.asarray(value).astype(dtype, copy=True)

    return {
        "glyphs": get("glyphs", (MAP_ROWS, MAP_COLS), np.int16),
        "blstats": get("blstats", (STATS_SIZE,), np.int64),
        "inv_glyphs": get("inv_glyphs", (55,), np.int16),
        "inv_letters": get("inv_letters", (55,), np.uint8),
        "inv_oclasses": get("inv_oclasses", (55,), np.uint8),
        "message": get("message", (MESSAGE_SIZE,), np.uint8),
        "tty_cursor": get("tty_cursor", (2,), np.uint8),
        "misc": get("misc", (3,), np.int32),
    }
