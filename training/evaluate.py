"""Deterministic evaluation of a trained policy on fixed seeds."""

from __future__ import annotations

import numpy as np
import torch
from ascender.memory import MapMemory
from nethackers.arena.environment import make_environment
from nethackers.arena.seeds import trajectory_spec

from training.model import AscenderNet

from .envs import select_obs
from .ppo import NO_PREVIOUS_ACTION, to_tensor


@torch.no_grad()
def evaluate(
    model: AscenderNet,
    character: str,
    *,
    episodes: int = 5,
    max_steps: int = 2000,
    device: torch.device,
    secret: str = "eval",
    evaluation_id: str = "eval",
) -> dict[str, float]:
    model.eval()
    rows = []
    for episode in range(episodes):
        torch.manual_seed(episode)
        env = make_environment(max_steps, 10_000, character)
        obs = select_obs(env.reset(trajectory_spec(secret, evaluation_id, episode)))
        hidden = model.initial_hidden(1, device)
        prev_action = NO_PREVIOUS_ACTION
        prev_reward = 0.0
        prev_turn = 0.0
        option = 0
        option_step = 0
        memory = MapMemory(model.cfg.memory_crop) if model.cfg.map_memory else None
        last_score = int(obs["blstats"][9])
        last_time = int(obs["blstats"][20])
        steps = 0
        done = False
        while steps < max_steps and not done:
            score = int(obs["blstats"][9])
            turn = int(obs["blstats"][20])
            prev_reward = float(np.arcsinh((score - last_score) / 8.0))
            prev_turn = float(np.clip(turn - last_time, 0, 1))
            last_score = score
            last_time = turn
            batch = {key: value[None] for key, value in obs.items()}
            if memory is not None:
                memory.update(obs["glyphs"], obs["blstats"])
                glyph_crop, visited_crop = memory.crop(obs["blstats"])
                batch["mem_glyph"] = glyph_crop[None]
                batch["mem_visited"] = visited_crop[None]
            option_t = None
            if model.cfg.hierarchical:
                if option_step == 0:
                    high_logits = model.high_logits(hidden)
                    option = int(torch.multinomial(torch.softmax(high_logits, -1), 1))
                option_t = torch.tensor([option], device=device)
            out = model.forward_step(
                to_tensor(batch, device),
                torch.tensor([prev_action], device=device),
                torch.tensor([prev_reward], device=device, dtype=torch.float32),
                torch.tensor([prev_turn], device=device, dtype=torch.float32),
                hidden,
                option_t,
            )
            action = int(torch.multinomial(torch.softmax(out.logits, -1), 1))
            hidden = out.hidden
            obs_raw, _, terminated, truncated = env.step(action)
            obs = select_obs(obs_raw)
            prev_action = action
            steps += 1
            done = bool(terminated or truncated)
            option_step += 1
            if (
                model.cfg.option_critic
                and model.cfg.min_option_length <= option_step < model.cfg.option_length
                and not done
            ):
                stop_prob = torch.sigmoid(model.termination_logits(hidden)).item()
                if torch.rand(()).item() < stop_prob:
                    option_step = 0
            if option_step >= model.cfg.option_length or done:
                option_step = 0
        metrics = env.metrics()
        rows.append(
            {
                "progress": metrics.progress,
                "depth": metrics.max_depth,
                "turns": metrics.turns,
                "steps": steps,
                "ascended": float(metrics.ascended),
                "milestone": metrics.milestone,
            }
        )
        env.close()
    progress = np.array([row["progress"] for row in rows])
    return {
        "eval_progress_mean": float(progress.mean()),
        "eval_progress_median": float(np.median(progress)),
        "eval_progress_max": float(progress.max()),
        "eval_depth_mean": float(np.mean([row["depth"] for row in rows])),
        "eval_turns_mean": float(np.mean([row["turns"] for row in rows])),
        "eval_steps_mean": float(np.mean([row["steps"] for row in rows])),
        "eval_episodes": float(episodes),
    }
