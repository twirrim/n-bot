"""Export PyTorch weights to the NumPy format the submission loads."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from ascender.config import ModelConfig

from training.model import AscenderNet


def export(model: AscenderNet, cfg: ModelConfig, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {
        key: value.detach().cpu().numpy().astype(np.float32)
        for key, value in model.state_dict().items()
    }
    np.savez_compressed(out / "model.npz", **arrays)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    return out
