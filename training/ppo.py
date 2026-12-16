"""Rollout collection and PPO updates for AscenderNet."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from ascender.config import ACTION_VOCAB
from torch.distributions import Categorical

from training.model import AscenderNet

from .envs import OBS_KEYS, VecNetHack

NO_PREVIOUS_ACTION = ACTION_VOCAB - 1


def stack_obs(obs_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {key: np.stack([obs[key] for obs in obs_list]) for key in OBS_KEYS}


def to_tensor(
    obs: dict[str, np.ndarray], device: torch.device
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key, value in obs.items():
        if value.dtype.kind in "iu":
            out[key] = torch.as_tensor(value, device=device, dtype=torch.long)
        else:
            out[key] = torch.as_tensor(value, device=device, dtype=torch.float32)
    return out


@dataclass
class Carry:
    obs: list[dict[str, np.ndarray]]
    hidden: torch.Tensor | None
    prev_action: np.ndarray
    prev_reward: np.ndarray
    prev_turn: np.ndarray
    option: np.ndarray | None = None
    option_step: np.ndarray | None = None


@dataclass
class Rollout:
    obs: dict[str, np.ndarray]
    prev_action: np.ndarray
    prev_reward: np.ndarray
    prev_turn: np.ndarray
    actions: np.ndarray
    logprobs: np.ndarray
    values: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    initial_hidden: torch.Tensor | None
    last_value: np.ndarray
    option: np.ndarray | None = None
    option_start: np.ndarray | None = None
    high_logprobs: np.ndarray | None = None

    def __len__(self) -> int:
        return self.actions.shape[0]


@torch.no_grad()
def collect(
    model: AscenderNet,
    vec: VecNetHack,
    steps: int,
    device: torch.device,
    carry: Carry | None = None,
) -> tuple[Rollout, Carry, dict[str, float]]:
    model.eval()
    n = vec.n_envs
    hierarchical = model.cfg.hierarchical
    if carry is None:
        obs = vec.reset()
        carry = Carry(
            obs,
            model.initial_hidden(n, device),
            np.full(n, NO_PREVIOUS_ACTION),
            np.zeros(n, np.float32),
            np.zeros(n, np.float32),
        )
    if hierarchical and carry.option is None:
        carry.option = np.zeros(n, np.int64)
        carry.option_step = np.zeros(n, np.int64)

    first = carry.obs[0]
    obs_buf = {
        key: np.zeros((steps, n) + first[key].shape, dtype=first[key].dtype)
        for key in OBS_KEYS
    }
    prev_action_buf = np.zeros((steps, n), np.int64)
    prev_reward_buf = np.zeros((steps, n), np.float32)
    prev_turn_buf = np.zeros((steps, n), np.float32)
    action_buf = np.zeros((steps, n), np.int64)
    logprob_buf = np.zeros((steps, n), np.float32)
    value_buf = np.zeros((steps, n), np.float32)
    reward_buf = np.zeros((steps, n), np.float32)
    done_buf = np.zeros((steps, n), np.float32)
    option_buf = np.zeros((steps, n), np.int64)
    option_start_buf = np.zeros((steps, n), np.float32)
    high_logprob_buf = np.zeros((steps, n), np.float32)

    option = carry.option
    option_step = carry.option_step
    hidden = carry.hidden
    prev_action, prev_reward, prev_turn, obs = (
        carry.prev_action,
        carry.prev_reward,
        carry.prev_turn,
        carry.obs,
    )
    total_reward = 0.0
    depth_sum = 0.0
    xp_sum = 0.0
    deaths = 0
    max_depth = 0
    turn_sum = 0.0
    noops = 0
    for t in range(steps):
        depths = [int(o["blstats"][12]) for o in obs]
        depth_sum += float(np.sum(depths))
        max_depth = max(max_depth, max(depths))
        xp_sum += float(np.sum([o["blstats"][18] for o in obs]))
        turn_sum += float(np.sum(prev_turn))
        noops += int(np.sum(prev_turn <= 0))
        batch = stack_obs(obs)
        pa = torch.as_tensor(prev_action, device=device)
        pr = torch.as_tensor(prev_reward, device=device, dtype=torch.float32)
        pt = torch.as_tensor(prev_turn, device=device, dtype=torch.float32)
        option_t = None
        if hierarchical:
            starts = option_step == 0
            high_dist = Categorical(logits=model.high_logits(hidden))
            sampled = high_dist.sample().cpu().numpy()
            option = np.where(starts, sampled, option)
            high_lp = (
                high_dist.log_prob(torch.as_tensor(option, device=device)).cpu().numpy()
            )
            option_buf[t] = option
            option_start_buf[t] = starts.astype(np.float32)
            high_logprob_buf[t] = np.where(starts, high_lp, 0.0)
            option_t = torch.as_tensor(option, device=device)
        out = model.forward_step(to_tensor(batch, device), pa, pr, pt, hidden, option_t)
        dist = Categorical(logits=out.logits)
        actions = dist.sample()
        logprobs = dist.log_prob(actions)

        for key in OBS_KEYS:
            obs_buf[key][t] = batch[key]
        prev_action_buf[t] = prev_action
        prev_reward_buf[t] = prev_reward
        prev_turn_buf[t] = prev_turn
        action_buf[t] = actions.cpu().numpy()
        logprob_buf[t] = logprobs.cpu().numpy()
        value_buf[t] = out.value.cpu().numpy()

        next_obs, rewards, dones, _ = vec.step(actions.tolist())
        done_arr = np.asarray(dones, dtype=np.float32)
        scores = np.array([o["blstats"][9] for o in obs], dtype=np.float64)
        next_scores = np.array([o["blstats"][9] for o in next_obs], dtype=np.float64)
        times = np.array([o["blstats"][20] for o in obs], dtype=np.float64)
        next_times = np.array([o["blstats"][20] for o in next_obs], dtype=np.float64)
        reward_buf[t] = rewards
        done_buf[t] = done_arr
        total_reward += float(np.sum(rewards))
        deaths += int(done_arr.sum())

        hidden = out.hidden
        if hidden is not None:
            hidden = hidden * torch.as_tensor(1.0 - done_arr, device=device).unsqueeze(
                -1
            )
        prev_action = np.where(done_arr > 0, NO_PREVIOUS_ACTION, actions.cpu().numpy())
        prev_reward = np.where(
            done_arr > 0, 0.0, np.arcsinh((next_scores - scores) / 8.0)
        ).astype(np.float32)
        prev_turn = np.where(
            done_arr > 0, 0.0, np.clip(next_times - times, 0, 1)
        ).astype(np.float32)
        if hierarchical:
            option_step = option_step + 1
            option_step[done_arr > 0] = 0
            option_step[option_step >= model.cfg.option_length] = 0
        obs = next_obs

    # Bootstrap the slice boundary without advancing the carried hidden state.
    last_batch = to_tensor(stack_obs(obs), device)
    last_option = None
    if hierarchical:
        # If an option just expired, the next step draws a fresh one; sample it
        # so the bootstrap value is an unbiased estimate under the manager.
        bootstrap_option = option.copy()
        fresh = option_step == 0
        if fresh.any():
            sampled = (
                Categorical(logits=model.high_logits(hidden)).sample().cpu().numpy()
            )
            bootstrap_option = np.where(fresh, sampled, bootstrap_option)
        last_option = torch.as_tensor(bootstrap_option, device=device)
    out = model.forward_step(
        last_batch,
        torch.as_tensor(prev_action, device=device),
        torch.as_tensor(prev_reward, device=device, dtype=torch.float32),
        torch.as_tensor(prev_turn, device=device, dtype=torch.float32),
        hidden,
        last_option,
    )
    last_value = out.value.cpu().numpy()

    rollout = Rollout(
        obs_buf,
        prev_action_buf,
        prev_reward_buf,
        prev_turn_buf,
        action_buf,
        logprob_buf,
        value_buf,
        reward_buf,
        done_buf,
        carry.hidden,
        last_value,
        option_buf if hierarchical else None,
        option_start_buf if hierarchical else None,
        high_logprob_buf if hierarchical else None,
    )
    carry = Carry(obs, hidden, prev_action, prev_reward, prev_turn, option, option_step)
    return (
        rollout,
        carry,
        {
            "rollout_reward": total_reward / n,
            "mean_depth": depth_sum / (steps * n),
            "max_depth": max_depth,
            "mean_xp": xp_sum / (steps * n),
            "noop_frac": noops / (steps * n),
            "turns_per_step": turn_sum / (steps * n),
            "deaths_per_1k": 1000.0 * deaths / (steps * n),
        },
    )


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: np.ndarray,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    steps = rewards.shape[0]
    advantages = np.zeros_like(rewards)
    last_adv = np.zeros(rewards.shape[1], dtype=np.float32)
    for t in reversed(range(steps)):
        next_value = last_value if t == steps - 1 else values[t + 1]
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        last_adv = delta + gamma * lam * nonterminal * last_adv
        advantages[t] = last_adv
    return advantages, advantages + values


def option_advantages(advantages: np.ndarray, option_start: np.ndarray) -> np.ndarray:
    """Mean low-level advantage of the option that starts at each start step.

    The option is the unit of the high-level decision, so its advantage is the
    average advantage of the steps it produced. Both levels are on-policy from
    the same rollout, so no extra value head is needed for the manager.
    """
    steps, n = advantages.shape
    out = np.zeros_like(advantages)
    for e in range(n):
        starts = np.flatnonzero(option_start[:, e] > 0)
        for i, start in enumerate(starts):
            end = starts[i + 1] if i + 1 < len(starts) else steps
            out[start, e] = advantages[start:end, e].mean()
    return out


def ppo_update(
    model: AscenderNet,
    optimizer: torch.optim.Optimizer,
    rollout: Rollout,
    *,
    device: torch.device,
    epochs: int = 4,
    minibatch_envs: int = 4,
    clip: float = 0.2,
    gamma: float = 0.995,
    lam: float = 0.95,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01,
    aux_coef: float = 0.01,
    high_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    rng: np.random.Generator,
) -> dict[str, float]:
    model.train()
    steps, n = rollout.actions.shape
    hierarchical = model.cfg.hierarchical
    advantages, returns = compute_gae(
        rollout.rewards, rollout.values, rollout.dones, rollout.last_value, gamma, lam
    )
    adv_mean, adv_std = advantages.mean(), advantages.std() + 1e-8
    advantages = (advantages - adv_mean) / adv_std
    opt_adv = (
        option_advantages(advantages, rollout.option_start) if hierarchical else None
    )

    actions = torch.as_tensor(rollout.actions, device=device)
    old_logprobs = torch.as_tensor(rollout.logprobs, device=device)
    returns_t = torch.as_tensor(returns, device=device)
    adv_t = torch.as_tensor(advantages, device=device)

    stats: dict[str, list[float]] = {
        "policy_loss": [],
        "value_loss": [],
        "entropy": [],
        "approx_kl": [],
        "clip_frac": [],
        "aux_loss": [],
        "expert_entropy": [],
        "high_policy_loss": [],
        "option_entropy": [],
    }
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, minibatch_envs):
            idx = order[start : start + minibatch_envs]
            m = len(idx)
            mb_obs = {
                key: value[:, idx].reshape((steps * m,) + value.shape[2:])
                for key, value in rollout.obs.items()
            }
            mb_obs_t = to_tensor(mb_obs, device)
            pa = torch.as_tensor(rollout.prev_action[:, idx].reshape(-1), device=device)
            pr = torch.as_tensor(
                rollout.prev_reward[:, idx].reshape(-1),
                device=device,
                dtype=torch.float32,
            )
            pt = torch.as_tensor(
                rollout.prev_turn[:, idx].reshape(-1),
                device=device,
                dtype=torch.float32,
            )
            features = model.encode(mb_obs_t, pa, pr, pt).view(steps, m, -1)
            if hierarchical:
                mb_option = rollout.option[:, idx]
                mb_start = rollout.option_start[:, idx]
                mb_high_old = rollout.high_logprobs[:, idx]
                mb_opt_adv = opt_adv[:, idx]

            hidden = (
                None if rollout.initial_hidden is None else rollout.initial_hidden[idx]
            )
            high_losses: list[torch.Tensor] = []
            high_entropies: list[torch.Tensor] = []
            if model.gru is not None:
                assert hidden is not None
                hiddens = []
                for t in range(steps):
                    x = features[t]
                    if hierarchical:
                        start_mask = torch.as_tensor(mb_start[t], device=device).bool()
                        if start_mask.any():
                            high_dist = Categorical(logits=model.high_logits(hidden))
                            chosen = torch.as_tensor(mb_option[t], device=device)
                            new_high = high_dist.log_prob(chosen)
                            old_high = torch.as_tensor(mb_high_old[t], device=device)
                            option_adv_t = torch.as_tensor(mb_opt_adv[t], device=device)
                            high_ratio = torch.exp(new_high - old_high)
                            high_loss = -torch.min(
                                high_ratio * option_adv_t,
                                torch.clamp(high_ratio, 1 - clip, 1 + clip)
                                * option_adv_t,
                            )
                            high_losses.append(high_loss[start_mask].mean())
                            high_entropies.append(
                                high_dist.entropy()[start_mask].mean()
                            )
                        chosen_t = torch.as_tensor(mb_option[t], device=device)
                        x = torch.cat([x, model.option_emb(chosen_t)], dim=-1)
                    hidden = model.gru(x, hidden)
                    hiddens.append(hidden)
                    done = torch.as_tensor(
                        rollout.dones[t, idx], device=device
                    ).unsqueeze(-1)
                    hidden = hidden * (1.0 - done)
                latent = torch.stack(hiddens).reshape(steps * m, -1)
            else:
                latent = features.reshape(steps * m, -1)

            logits, aux, gate = model.moe(latent)
            logits = model.mask_logits(logits)
            values = model.value(latent).squeeze(-1)
            dist = Categorical(logits=logits)
            new_logprobs = dist.log_prob(actions[:, idx].reshape(-1))
            mb_adv = adv_t[:, idx].reshape(-1)
            mb_returns = returns_t[:, idx].reshape(-1)
            mb_old = old_logprobs[:, idx].reshape(-1)

            ratio = torch.exp(new_logprobs - mb_old)
            policy_loss = -torch.min(
                ratio * mb_adv, torch.clamp(ratio, 1 - clip, 1 + clip) * mb_adv
            ).mean()
            value_loss = 0.5 * ((values - mb_returns) ** 2).mean()
            entropy = dist.entropy().mean()
            high_loss = (
                torch.stack(high_losses).mean()
                if high_losses
                else torch.zeros((), device=device)
            )
            high_entropy = (
                torch.stack(high_entropies).mean()
                if high_entropies
                else torch.zeros((), device=device)
            )
            loss = (
                policy_loss
                + vf_coef * value_loss
                - ent_coef * entropy
                + aux_coef * aux
                + high_coef * high_loss
                - ent_coef * high_entropy
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1) - (new_logprobs - mb_old)).mean()
                stats["policy_loss"].append(float(policy_loss))
                stats["value_loss"].append(float(value_loss))
                stats["entropy"].append(float(entropy))
                stats["approx_kl"].append(float(approx_kl))
                stats["clip_frac"].append(
                    float(((ratio - 1).abs() > clip).float().mean())
                )
                stats["aux_loss"].append(float(aux))
                stats["high_policy_loss"].append(float(high_loss))
                stats["option_entropy"].append(float(high_entropy))
                probs = gate.mean(0)
                stats["expert_entropy"].append(
                    float(-(probs * torch.log(probs + 1e-9)).sum())
                )

    return {key: float(np.mean(value)) for key, value in stats.items()}
