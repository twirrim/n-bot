"""NetHackers submission entrypoint.

Inference only: NumPy weights from ``weights/`` and no training imports. The
arena image has NLE and NumPy but not PyTorch, so nothing here may import it.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from ascender.inference import NumpyPolicy, normalize_observation

NO_PREVIOUS_ACTION = 121


def _wait_action() -> int:
    try:
        from nle.nethack import ACTIONS, MiscDirection

        return next(
            i for i, action in enumerate(ACTIONS) if action == MiscDirection.WAIT
        )
    except Exception:  # noqa: BLE001 - a missing import must not crash startup
        return 18  # WAIT in the pinned NLE action table


class Bot:
    def __init__(self, weights_dir: Path | None = None) -> None:
        self._policy = NumpyPolicy.load(
            weights_dir or Path(__file__).resolve().parent / "weights"
        )
        self._fallback = _wait_action()
        self._hidden = None
        self._prev_action = NO_PREVIOUS_ACTION
        self._prev_reward = 0.0
        self._prev_turn = 0.0
        self._last_score = 0
        self._last_time = 0

    def reset(self, initial_observation: Mapping[str, Any]) -> None:
        self._policy.reset()
        self._hidden = self._policy.initial_hidden()
        self._prev_action = NO_PREVIOUS_ACTION
        self._prev_reward = 0.0
        self._prev_turn = 0.0
        blstats = initial_observation.get("blstats")
        self._last_score = int(blstats[9]) if blstats is not None else 0
        self._last_time = int(blstats[20]) if blstats is not None else 0

    def act(self, observation: Mapping[str, Any]) -> int:
        try:
            obs = normalize_observation(observation)
            score = int(obs["blstats"][9])
            turn = int(obs["blstats"][20])
            self._prev_reward = float(np.arcsinh((score - self._last_score) / 8.0))
            self._prev_turn = float(np.clip(turn - self._last_time, 0, 1))
            self._last_score = score
            self._last_time = turn
            action, self._hidden = self._policy.act(
                obs,
                self._prev_action,
                self._prev_reward,
                self._prev_turn,
                self._hidden,
                deterministic=False,
            )
            if not 0 <= action < 121:
                return self._fallback
            self._prev_action = action
            return action
        except Exception:  # noqa: BLE001 - act() must never raise into the arena
            return self._fallback

    def close(self) -> None:
        self._hidden = None


def make_agent() -> Bot:
    return Bot()
