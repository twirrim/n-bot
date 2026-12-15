"""Export a training checkpoint to the NumPy weights the submission loads."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "learned-ascender"))

from ascender.config import ModelConfig

from training.export import export
from training.model import AscenderNet


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out_dir")
    args = p.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    cfg = ModelConfig.from_dict(checkpoint["cfg"])
    model = AscenderNet(cfg)
    # Old checkpoints predate buffers such as action_mask; the constructor
    # already installs the current defaults for anything missing.
    model.load_state_dict(checkpoint["model"], strict=False)
    print(f"exported {export(model, cfg, args.out_dir)}")


if __name__ == "__main__":
    main()
