"""Rollout collection and PPO updates for AscenderNet."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from ascender.config import ACTION_VOCAB
from ascender.memory import MapMemory
from torch.distributions import Bernoulli, Categorical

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
    memory: list | None = None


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
    termination: np.ndarray | None = None
    termination_logprobs: np.ndarray | None = None
    termination_mask: np.ndarray | None = None
    manager_values: np.ndarray | None = None
    last_manager_value: np.ndarray | None = None
    hp_frac: np.ndarray | None = None
    hunger: np.ndarray | None = None
    death_soon: np.ndarray | None = None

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
    option_critic = model.cfg.option_critic
    aux_heads = model.cfg.aux_heads
    map_memory = model.cfg.map_memory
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
    if map_memory and carry.memory is None:
        carry.memory = [MapMemory(model.cfg.memory_crop) for _ in range(n)]

    first = carry.obs[0]
    obs_buf = {
        key: np.zeros((steps, n) + first[key].shape, dtype=first[key].dtype)
        for key in OBS_KEYS
    }
    if map_memory:
        crop = model.cfg.memory_crop
        obs_buf["mem_glyph"] = np.zeros((steps, n, crop, crop), np.int16)
        obs_buf["mem_visited"] = np.zeros((steps, n, crop, crop), np.uint8)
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
    termination_buf = np.zeros((steps, n), np.float32)
    termination_logprob_buf = np.zeros((steps, n), np.float32)
    termination_mask_buf = np.zeros((steps, n), np.float32)
    manager_value_buf = np.zeros((steps, n), np.float32)
    hp_frac_buf = np.zeros((steps, n), np.float32)
    hunger_buf = np.zeros((steps, n), np.float32)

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
        if aux_heads:
            hp = np.array([o["blstats"][10] for o in obs], np.float32)
            hp_max = np.maximum(
                np.array([o["blstats"][11] for o in obs], np.float32), 1.0
            )
            hp_frac_buf[t] = hp / hp_max
            hunger_buf[t] = np.array([o["blstats"][21] for o in obs], np.float32) / 6.0
        xp_sum += float(np.sum([o["blstats"][18] for o in obs]))
        turn_sum += float(np.sum(prev_turn))
        noops += int(np.sum(prev_turn <= 0))
        batch = stack_obs(obs)
        if map_memory:
            crop = model.cfg.memory_crop
            mem_glyph = np.zeros((n, crop, crop), np.int16)
            mem_visited = np.zeros((n, crop, crop), np.uint8)
            for i in range(n):
                memory = carry.memory[i]
                memory.update(obs[i]["glyphs"], obs[i]["blstats"])
                glyph_crop, visited_crop = memory.crop(obs[i]["blstats"])
                mem_glyph[i] = glyph_crop
                mem_visited[i] = visited_crop
            batch["mem_glyph"] = mem_glyph
            batch["mem_visited"] = mem_visited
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
            if option_critic:
                manager_value_buf[t] = np.where(
                    starts,
                    model.manager_value_estimate(hidden).cpu().numpy(),
                    0.0,
                )
            option_t = torch.as_tensor(option, device=device)
        out = model.forward_step(to_tensor(batch, device), pa, pr, pt, hidden, option_t)
        dist = Categorical(logits=out.logits)
        actions = dist.sample()
        logprobs = dist.log_prob(actions)

        for key in batch:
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
        if map_memory:
            for i in range(n):
                if done_arr[i] > 0:
                    carry.memory[i] = MapMemory(model.cfg.memory_crop)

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
            if option_critic:
                # Terminate only between the minimum and maximum option
                # length; a death ends the option for free.
                can_end = (
                    (option_step >= model.cfg.min_option_length)
                    & (option_step < model.cfg.option_length)
                    & (done_arr == 0)
                )
                term_dist = Bernoulli(logits=model.termination_logits(hidden))
                sampled_term = term_dist.sample().cpu().numpy()
                termination_buf[t] = np.where(can_end, sampled_term, 0.0)
                term_lp = term_dist.log_prob(
                    torch.as_tensor(termination_buf[t], device=device)
                )
                termination_logprob_buf[t] = np.where(
                    can_end, term_lp.cpu().numpy(), 0.0
                )
                termination_mask_buf[t] = can_end.astype(np.float32)
                option_step[termination_buf[t] > 0] = 0
            option_step[done_arr > 0] = 0
            option_step[option_step >= model.cfg.option_length] = 0
        obs = next_obs

    # Bootstrap the slice boundary without advancing the carried hidden state.
    last_raw = stack_obs(obs)
    if map_memory:
        crop = model.cfg.memory_crop
        mem_glyph = np.zeros((n, crop, crop), np.int16)
        mem_visited = np.zeros((n, crop, crop), np.uint8)
        for i in range(n):
            memory = carry.memory[i]
            memory.update(obs[i]["glyphs"], obs[i]["blstats"])
            glyph_crop, visited_crop = memory.crop(obs[i]["blstats"])
            mem_glyph[i] = glyph_crop
            mem_visited[i] = visited_crop
        last_raw["mem_glyph"] = mem_glyph
        last_raw["mem_visited"] = mem_visited
    last_batch = to_tensor(last_raw, device)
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
    last_manager_value = (
        model.manager_value_estimate(hidden).cpu().numpy() if option_critic else None
    )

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
        termination_buf if option_critic else None,
        termination_logprob_buf if option_critic else None,
        termination_mask_buf if option_critic else None,
        manager_value_buf if option_critic else None,
        last_manager_value,
        hp_frac_buf if aux_heads else None,
        hunger_buf if aux_heads else None,
        death_within(done_buf, model.cfg.aux_death_horizon) if aux_heads else None,
    )
    carry = Carry(
        obs,
        hidden,
        prev_action,
        prev_reward,
        prev_turn,
        option,
        option_step,
        carry.memory,
    )
    term_samples = float(termination_mask_buf.sum())
    termination_rate = float(
        (termination_buf * termination_mask_buf).sum() / max(term_samples, 1.0)
    )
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
            "termination_rate": termination_rate,
        },
    )


def death_within(dones: np.ndarray, horizon: int) -> np.ndarray:
    """1 at each step if the episode ends within the next ``horizon`` steps."""
    steps, n = dones.shape
    out = np.zeros((steps, n), np.float32)
    for t in range(steps):
        out[t] = dones[t : t + horizon].max(0)
    return out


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


def option_gae(
    rewards: np.ndarray,
    dones: np.ndarray,
    option_start: np.ndarray,
    manager_values: np.ndarray,
    last_manager_value: np.ndarray,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """GAE over options (a semi-MDP: each option has its own discount).

    Fills the advantage and return at each option start; other steps stay
    zero. The option's reward is the discounted sum of its step rewards and
    the bootstrap is the manager value at the next start.
    """
    steps, n = rewards.shape
    adv = np.zeros((steps, n), np.float32)
    ret = np.zeros((steps, n), np.float32)
    for e in range(n):
        starts = np.flatnonzero(option_start[:, e] > 0)
        next_adv = 0.0
        for i in range(len(starts) - 1, -1, -1):
            start = int(starts[i])
            end = int(starts[i + 1]) if i + 1 < len(starts) else steps
            disc, option_return = 1.0, 0.0
            for k in range(start, end):
                option_return += disc * rewards[k, e]
                disc *= gamma
            terminal = bool(dones[end - 1, e]) if end - 1 >= start else False
            if terminal:
                next_value = 0.0
            elif end < steps:
                next_value = manager_values[end, e]
            else:
                next_value = last_manager_value[e]
            delta = option_return + disc * next_value - manager_values[start, e]
            next_adv = delta + disc * lam * (0.0 if terminal else 1.0) * next_adv
            adv[start, e] = next_adv
            ret[start, e] = next_adv + manager_values[start, e]
    return adv, ret


def broadcast_option(values: np.ndarray, option_start: np.ndarray) -> np.ndarray:
    """Copy each option-start value across the steps of its option."""
    steps, n = values.shape
    out = np.zeros_like(values)
    for e in range(n):
        current = 0.0
        for t in range(steps):
            if option_start[t, e] > 0:
                current = values[t, e]
            out[t, e] = current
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
    aux_head_coef: float = 0.05,
    high_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    rng: np.random.Generator,
) -> dict[str, float]:
    model.train()
    steps, n = rollout.actions.shape
    hierarchical = model.cfg.hierarchical
    option_critic = model.cfg.option_critic
    advantages, returns = compute_gae(
        rollout.rewards, rollout.values, rollout.dones, rollout.last_value, gamma, lam
    )
    adv_mean, adv_std = advantages.mean(), advantages.std() + 1e-8
    advantages = (advantages - adv_mean) / adv_std
    if hierarchical:
        if option_critic:
            opt_adv, opt_ret = option_gae(
                rollout.rewards,
                rollout.dones,
                rollout.option_start,
                rollout.manager_values,
                rollout.last_manager_value,
                gamma,
                lam,
            )
            step_adv = broadcast_option(opt_adv, rollout.option_start)
        else:
            opt_adv = option_advantages(advantages, rollout.option_start)
            opt_ret = None
            step_adv = None
    else:
        opt_adv = opt_ret = step_adv = None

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
        "termination_loss": [],
        "termination_entropy": [],
        "manager_value_loss": [],
        "aux_head_loss": [],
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
            if model.cfg.aux_heads:
                mb_hp = torch.as_tensor(
                    rollout.hp_frac[:, idx].reshape(-1), device=device
                )
                mb_hunger = torch.as_tensor(
                    rollout.hunger[:, idx].reshape(-1), device=device
                )
                mb_death = torch.as_tensor(
                    rollout.death_soon[:, idx].reshape(-1), device=device
                )
            if hierarchical:
                mb_option = rollout.option[:, idx]
                mb_start = rollout.option_start[:, idx]
                mb_high_old = rollout.high_logprobs[:, idx]
                mb_opt_adv = opt_adv[:, idx]
                if option_critic:
                    mb_term = rollout.termination[:, idx]
                    mb_term_old = rollout.termination_logprobs[:, idx]
                    mb_term_mask = rollout.termination_mask[:, idx]
                    mb_step_adv = step_adv[:, idx]
                    mb_opt_ret = opt_ret[:, idx]

            hidden = (
                None if rollout.initial_hidden is None else rollout.initial_hidden[idx]
            )
            high_losses: list[torch.Tensor] = []
            high_entropies: list[torch.Tensor] = []
            termination_losses: list[torch.Tensor] = []
            termination_entropies: list[torch.Tensor] = []
            manager_value_losses: list[torch.Tensor] = []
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
                            if option_critic:
                                manager_v = model.manager_value_estimate(hidden)
                                manager_target = torch.as_tensor(
                                    mb_opt_ret[t], device=device
                                )
                                manager_value_losses.append(
                                    (
                                        0.5
                                        * ((manager_v - manager_target) ** 2)[
                                            start_mask
                                        ]
                                    ).mean()
                                )
                        chosen_t = torch.as_tensor(mb_option[t], device=device)
                        x = torch.cat([x, model.option_emb(chosen_t)], dim=-1)
                    hidden = model.gru(x, hidden)
                    hiddens.append(hidden)
                    done = torch.as_tensor(
                        rollout.dones[t, idx], device=device
                    ).unsqueeze(-1)
                    hidden = hidden * (1.0 - done)
                    if option_critic:
                        term_mask = torch.as_tensor(
                            mb_term_mask[t], device=device
                        ).bool()
                        if term_mask.any():
                            term_dist = Bernoulli(
                                logits=model.termination_logits(hidden)
                            )
                            new_term = term_dist.log_prob(
                                torch.as_tensor(mb_term[t], device=device)
                            )
                            old_term = torch.as_tensor(mb_term_old[t], device=device)
                            term_ratio = torch.exp(new_term - old_term)
                            term_adv = torch.as_tensor(mb_step_adv[t], device=device)
                            term_loss = -torch.min(
                                term_ratio * term_adv,
                                torch.clamp(term_ratio, 1 - clip, 1 + clip) * term_adv,
                            )
                            termination_losses.append(term_loss[term_mask].mean())
                            termination_entropies.append(
                                term_dist.entropy()[term_mask].mean()
                            )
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
            if model.aux_hp is not None:
                aux_hp, aux_hunger, aux_death = model.aux_outputs(latent)
                aux_head_loss = (
                    torch.nn.functional.mse_loss(aux_hp, mb_hp)
                    + torch.nn.functional.mse_loss(aux_hunger, mb_hunger)
                    + torch.nn.functional.binary_cross_entropy_with_logits(
                        aux_death, mb_death
                    )
                )
            else:
                aux_head_loss = torch.zeros((), device=device)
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
            termination_loss = (
                torch.stack(termination_losses).mean()
                if termination_losses
                else torch.zeros((), device=device)
            )
            termination_entropy = (
                torch.stack(termination_entropies).mean()
                if termination_entropies
                else torch.zeros((), device=device)
            )
            manager_value_loss = (
                torch.stack(manager_value_losses).mean()
                if manager_value_losses
                else torch.zeros((), device=device)
            )
            loss = (
                policy_loss
                + vf_coef * value_loss
                - ent_coef * entropy
                + aux_coef * aux
                + aux_head_coef * aux_head_loss
                + high_coef * (high_loss + termination_loss)
                - ent_coef * (high_entropy + termination_entropy)
                + vf_coef * manager_value_loss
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
                stats["termination_loss"].append(float(termination_loss))
                stats["termination_entropy"].append(float(termination_entropy))
                stats["manager_value_loss"].append(float(manager_value_loss))
                stats["aux_head_loss"].append(float(aux_head_loss))
                probs = gate.mean(0)
                stats["expert_entropy"].append(
                    float(-(probs * torch.log(probs + 1e-9)).sum())
                )

    return {key: float(np.mean(value)) for key, value in stats.items()}
