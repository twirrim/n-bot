"""Inspect what a checkpoint actually does: actions, no-ops, depth, progress."""

from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "learned-ascender"))

import nle.nethack as nh
from ascender.config import ModelConfig
from nethackers.arena.environment import make_environment
from nethackers.arena.seeds import trajectory_spec

from training.envs import select_obs
from training.model import AscenderNet
from training.ppo import NO_PREVIOUS_ACTION, to_tensor


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--character", default="val-dwa-law-fem")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--temperature", type=float, default=1.0)
    args = p.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    cfg = ModelConfig.from_dict(checkpoint["cfg"])
    model = AscenderNet(cfg)
    model.load_state_dict(checkpoint["model"], strict=False)
    model.eval()

    for episode in range(args.episodes):
        torch.manual_seed(episode)
        env = make_environment(args.max_steps, 10_000, args.character)
        full = env.reset(trajectory_spec("inspect", "inspect", episode))
        obs = select_obs(full)
        hidden = model.initial_hidden(1, torch.device("cpu"))
        prev_action, prev_reward, prev_turn = NO_PREVIOUS_ACTION, 0.0, 0.0
        last_score = int(obs["blstats"][9])
        last_time = int(obs["blstats"][20])
        option, option_step = 0, 0
        option_counts: collections.Counter[int] = collections.Counter()
        counts: collections.Counter[int] = collections.Counter()
        noops = 0
        stairs_seen: set[tuple[int, int]] = set()
        stairs_visited = 0
        down_on_stairs = 0
        done = False
        steps = 0
        while steps < args.max_steps and not done:
            ys, xs = np.where(full["chars"] == ord(">"))
            stairs_seen.update((int(y), int(x)) for y, x in zip(ys, xs))
            player = (int(obs["blstats"][1]), int(obs["blstats"][0]))
            on_stairs = player in stairs_seen
            if on_stairs:
                stairs_visited += 1
            score, turn = int(obs["blstats"][9]), int(obs["blstats"][20])
            prev_reward = float(np.arcsinh((score - last_score) / 8.0))
            prev_turn = float(np.clip(turn - last_time, 0, 1))
            last_score, last_time = score, turn
            batch = {key: value[None] for key, value in obs.items()}
            option_t = None
            with torch.no_grad():
                if model.cfg.hierarchical:
                    if option_step == 0:
                        high = torch.softmax(model.high_logits(hidden), -1)
                        option = int(torch.multinomial(high, 1))
                        option_counts[option] += 1
                    option_t = torch.tensor([option])
                out = model.forward_step(
                    to_tensor(batch, torch.device("cpu")),
                    torch.tensor([prev_action]),
                    torch.tensor([prev_reward]),
                    torch.tensor([prev_turn]),
                    hidden,
                    option_t,
                )
            probs = torch.softmax(out.logits / args.temperature, -1)
            action = int(torch.multinomial(probs, 1))
            if on_stairs and action == 17:
                down_on_stairs += 1
            hidden = out.hidden
            prev_action = action
            counts[action] += 1
            full, _, terminated, truncated = env.step(action)
            obs = select_obs(full)
            if int(obs["blstats"][20]) <= turn:
                noops += 1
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
        env.close()
        top = ", ".join(f"{nh.ACTIONS[a].name}:{c}" for a, c in counts.most_common(6))
        print(
            f"episode {episode} steps={steps} noop_frac={noops / max(steps, 1):.2f} "
            f"progress={metrics.progress:.4f} depth={metrics.max_depth} "
            f"turns={metrics.turns} milestone={metrics.milestone} "
            f"stairs_seen={len(stairs_seen)} stairs_steps={stairs_visited} "
            f"down_on_stairs={down_on_stairs}"
        )
        print(f"  actions: {top}")
        if model.cfg.hierarchical:
            print(f"  options: {dict(sorted(option_counts.items()))}")


if __name__ == "__main__":
    main()
