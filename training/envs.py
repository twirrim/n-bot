"""Vectorised NetHack environments for training.

Uses the same pinned NLE build and the same environment construction as the
arena (nethackers.arena.environment), so training sees exactly the observation
keys and action space the submission will see. Episodes are not truncated at a
small step count: a rollout is a fixed slice of an ongoing episode, and PPO
bootstraps at the slice boundary.
"""

from __future__ import annotations

import numpy as np
from nethackers.arena.environment import make_environment
from nethackers.arena.progress import NetHackProgress
from nethackers.arena.seeds import trajectory_spec

OBS_KEYS = (
    "glyphs",
    "blstats",
    "inv_glyphs",
    "inv_letters",
    "inv_oclasses",
    "message",
    "tty_cursor",
    "misc",
)


def select_obs(obs: dict) -> dict[str, np.ndarray]:
    # NLE reuses its observation buffers in place, so a view would be
    # overwritten on the next step. collect() compares consecutive
    # observations to derive the score/turn deltas the model consumes; with
    # views those deltas are always zero.
    return {key: np.array(obs[key], copy=True) for key in OBS_KEYS}


def squash_reward(reward: float) -> float:
    return float(np.sign(reward) * np.log1p(abs(reward)))


def shaping_potential(progress: float, blstats: np.ndarray, dense: bool) -> float:
    """Progress potential, optionally smoothed while still on Dlvl:1/Xp:1.

    The official metric is flat on the opening level until the first
    milestone; the dense variant adds a small linear term on the same two
    quantities (depth and experience level) so PPO gets a gradient there.
    """
    if not dense:
        return progress
    return progress + 0.01 * (
        max(0, int(blstats[12]) - 1) + max(0, int(blstats[18]) - 1)
    )


class VecNetHack:
    def __init__(
        self,
        n_envs: int,
        character: str,
        *,
        secret: str = "train",
        run_id: str = "run",
        shaping_coef: float = 5.0,
        exploration_coef: float = 0.0,
        noop_penalty: float = 0.0,
        dense_shaping: bool = False,
        max_steps: int = 1_000_000,
        no_progress_timeout: int = 10_000,
    ) -> None:
        self.n_envs = n_envs
        self.secret = secret
        self.run_id = run_id
        self.shaping_coef = shaping_coef
        self.exploration_coef = exploration_coef
        self.noop_penalty = noop_penalty
        self.dense_shaping = dense_shaping
        self.envs = [
            make_environment(max_steps, no_progress_timeout, character)
            for _ in range(n_envs)
        ]
        self._counters = [0] * n_envs
        self._progress = [NetHackProgress() for _ in range(n_envs)]
        self._last_progress = [0.0] * n_envs
        self._visits: list[dict[tuple[int, int, int], int]] = [
            {} for _ in range(n_envs)
        ]
        self._last_time = [0] * n_envs

    def _reset_one(self, i: int) -> dict[str, np.ndarray]:
        spec = trajectory_spec(self.secret, self.run_id, self._counters[i])
        self._counters[i] += 1
        obs = self.envs[i].reset(spec)
        self._progress[i] = NetHackProgress()
        self._last_progress[i] = 0.0
        self._visits[i] = {}
        self._last_time[i] = int(obs["blstats"][20])
        return select_obs(obs)

    def reset(self) -> list[dict[str, np.ndarray]]:
        return [self._reset_one(i) for i in range(self.n_envs)]

    def step(self, actions: list[int]):
        obs_out, rewards, dones, infos = [], [], [], []
        for i, action in enumerate(actions):
            obs, reward, terminated, truncated = self.envs[i].step(int(action))
            progress = self._progress[i].update(obs)
            potential = shaping_potential(progress, obs["blstats"], self.dense_shaping)
            shaped = squash_reward(reward)
            shaped += self.shaping_coef * (potential - self._last_progress[i])
            self._last_progress[i] = potential
            if self.exploration_coef:
                pos = (
                    int(obs["blstats"][12]),
                    int(obs["blstats"][0]),
                    int(obs["blstats"][1]),
                )
                count = self._visits[i].get(pos, 0) + 1
                self._visits[i][pos] = count
                shaped += self.exploration_coef / np.sqrt(count)
            turn = int(obs["blstats"][20])
            if self.noop_penalty and turn <= self._last_time[i]:
                shaped -= self.noop_penalty
            self._last_time[i] = turn
            done = bool(terminated or truncated)
            info = {
                "raw_reward": float(reward),
                "progress": progress,
                "terminated": terminated,
            }
            if done:
                obs = self._reset_one(i)
            obs_out.append(select_obs(obs))
            rewards.append(shaped)
            dones.append(done)
            infos.append(info)
        return obs_out, rewards, dones, infos

    def close(self) -> None:
        for env in self.envs:
            env.close()
