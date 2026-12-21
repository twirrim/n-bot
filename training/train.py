"""Train the learned NetHack policy.

    python -m training.train --total-steps 200000 --character val-dwa-law-fem

The environment is the same pinned NLE build the arena uses. Inference is
exported separately to learned-ascender/weights as NumPy arrays.
"""

from __future__ import annotations

import argparse
import json
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "learned-ascender"))

from ascender.config import FORBIDDEN_ACTIONS, ModelConfig

from training.model import AscenderNet

from .envs import VecNetHack
from .evaluate import evaluate
from .export import export
from .ppo import collect, ppo_update

# Movement, up/down, wait, more and escape. A curriculum phase that lets PPO
# learn to explore and descend before it has to discover the other commands.
MOVEMENT_ACTIONS = (0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 38)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--total-steps", type=int, default=200_000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--character", default="val-dwa-law-fem")
    p.add_argument("--run-name", default=None)
    p.add_argument("--log-dir", default=str(ROOT / "runs"))
    p.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch-envs", type=int, default=4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--aux-coef", type=float, default=0.01)
    p.add_argument("--shaping", type=float, default=5.0)
    p.add_argument(
        "--dense-shaping",
        action="store_true",
        help="add a linear depth/XP term to the shaping potential",
    )
    p.add_argument("--exploration", type=float, default=0.0)
    p.add_argument(
        "--exploration-decay",
        type=float,
        default=0.0,
        help="fraction of training over which the exploration bonus decays to zero",
    )
    p.add_argument(
        "--action-curriculum",
        type=float,
        default=0.0,
        help="fraction of training restricted to movement actions before opening the full set",
    )
    p.add_argument("--noop-penalty", type=float, default=0.0)
    p.add_argument("--recurrent", action="store_true")
    p.add_argument("--experts", type=int, default=1)
    p.add_argument("--top-k", type=int, default=1)
    p.add_argument(
        "--hierarchical",
        action="store_true",
        help="learned options: a high-level head picks one every --option-length steps",
    )
    p.add_argument("--n-options", type=int, default=8)
    p.add_argument("--option-length", type=int, default=16)
    p.add_argument("--option-emb", type=int, default=32)
    p.add_argument("--high-coef", type=float, default=0.5)
    p.add_argument(
        "--factored-actions",
        action="store_true",
        help="hierarchical softmax over NLE's structural action groups",
    )
    p.add_argument(
        "--option-critic",
        action="store_true",
        help="learned option termination plus a manager value head",
    )
    p.add_argument("--min-option-length", type=int, default=1)
    p.add_argument(
        "--aux-heads",
        action="store_true",
        help="predict HP, hunger and death-within-H from the latent",
    )
    p.add_argument("--aux-head-coef", type=float, default=0.05)
    p.add_argument(
        "--map-memory",
        action="store_true",
        help="feed an egocentric crop of the remembered per-level map",
    )
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-episodes", type=int, default=5)
    p.add_argument("--eval-max-steps", type=int, default=2000)
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument("--resume", default=None)
    p.add_argument("--export-to", default=None)
    return p.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _raise_keyboard_interrupt(signum, frame) -> None:
    # systemd stops the service with SIGTERM; turn that into the same path as
    # Ctrl-C so the finally block saves last.pt before the process exits.
    raise KeyboardInterrupt


def main() -> None:
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device)
    run_name = args.run_name or f"{args.character}-{int(time.time())}"
    run_dir = Path(args.log_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    cfg = ModelConfig(
        recurrent=args.recurrent,
        n_experts=args.experts,
        top_k=args.top_k,
        hierarchical=args.hierarchical,
        n_options=args.n_options,
        option_length=args.option_length,
        option_emb=args.option_emb,
        factored_actions=args.factored_actions,
        option_critic=args.option_critic,
        min_option_length=args.min_option_length,
        aux_heads=args.aux_heads,
        map_memory=args.map_memory,
    )
    model = AscenderNet(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    steps = 0
    update = 0
    best_progress = -1.0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        steps = int(checkpoint.get("steps", 0))
        update = int(checkpoint.get("update", 0))
        best_progress = float(checkpoint.get("best_progress", -1.0))
        print(f"resumed {args.resume} at steps={steps} update={update}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"run={run_name} params={n_params:,} cfg={cfg.to_dict()}")
    writer = SummaryWriter(log_dir=str(run_dir))
    vec = VecNetHack(
        args.n_envs,
        args.character,
        secret="train",
        # A resumed run moves to a fresh seed namespace so it does not replay
        # the episodes it already trained on.
        run_id=run_name if steps == 0 else f"{run_name}-r{steps}",
        shaping_coef=args.shaping,
        exploration_coef=args.exploration,
        noop_penalty=args.noop_penalty,
        dense_shaping=args.dense_shaping,
    )
    rng = np.random.default_rng(args.seed + steps)
    carry = None
    ckpt_dir = Path(args.checkpoint_dir) / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(name: str) -> None:
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "cfg": cfg.to_dict(),
                "steps": steps,
                "update": update,
                "best_progress": best_progress,
            },
            ckpt_dir / name,
        )

    try:
        while steps < args.total_steps:
            if (
                args.action_curriculum > 0
                and steps < args.total_steps * args.action_curriculum
            ):
                model.action_mask.fill_(False)
                model.action_mask[list(MOVEMENT_ACTIONS)] = True
            else:
                model.action_mask.fill_(True)
                model.action_mask[list(FORBIDDEN_ACTIONS)] = False
            if args.exploration_decay > 0:
                span = args.total_steps * args.exploration_decay
                vec.exploration_coef = args.exploration * max(0.0, 1.0 - steps / span)
            started = time.time()
            rollout, carry, rollout_stats = collect(
                model, vec, args.rollout, device, carry
            )
            stats = ppo_update(
                model,
                optimizer,
                rollout,
                device=device,
                epochs=args.epochs,
                minibatch_envs=args.minibatch_envs,
                clip=args.clip,
                gamma=args.gamma,
                lam=args.lam,
                vf_coef=args.vf_coef,
                ent_coef=args.ent_coef,
                aux_coef=args.aux_coef,
                aux_head_coef=args.aux_head_coef,
                high_coef=args.high_coef,
                rng=rng,
            )
            steps += args.rollout * args.n_envs
            update += 1
            stats.update(rollout_stats)
            stats["steps"] = steps
            stats["steps_per_second"] = (
                args.rollout * args.n_envs / (time.time() - started)
            )
            for key, value in stats.items():
                if key != "steps":
                    writer.add_scalar(key, value, steps)
            print(
                f"update {update} steps {steps} "
                f"reward {stats['rollout_reward']:.3f} "
                f"pi {stats['policy_loss']:.3f} v {stats['value_loss']:.3f} "
                f"ent {stats['entropy']:.3f} kl {stats['approx_kl']:.4f} "
                f"aux {stats['aux_loss']:.3f} sps {stats['steps_per_second']:.0f}"
            )

            if update % args.eval_every == 0:
                ev = evaluate(
                    model,
                    args.character,
                    episodes=args.eval_episodes,
                    max_steps=args.eval_max_steps,
                    device=device,
                )
                for key, value in ev.items():
                    writer.add_scalar(key, value, steps)
                print("  eval " + " ".join(f"{k}={v:.4f}" for k, v in ev.items()))
                if ev["eval_progress_mean"] > best_progress:
                    best_progress = ev["eval_progress_mean"]
                    save_checkpoint("best.pt")

            if update % args.checkpoint_every == 0:
                save_checkpoint("latest.pt")
                writer.flush()
    finally:
        save_checkpoint("last.pt")
        vec.close()
        model.action_mask.fill_(True)
        model.action_mask[list(FORBIDDEN_ACTIONS)] = False
        if args.export_to:
            target = export(model, cfg, ROOT / args.export_to)
            print(f"exported weights to {target}")
        writer.close()


if __name__ == "__main__":
    main()
