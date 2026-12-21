import numpy as np
import torch
from ascender.config import (
    EMPTY_INV_GLYPH,
    GLYPH_VOCAB,
    MAP_COLS,
    MAP_ROWS,
    MESSAGE_SIZE,
    STATS_SIZE,
)


def random_obs(batch: int = 3, memory: bool = False) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(0)
    inv_glyphs = rng.integers(0, GLYPH_VOCAB - 1, (batch, 55)).astype(np.int16)
    inv_glyphs[:, 4:] = EMPTY_INV_GLYPH
    obs = {
        "glyphs": torch.as_tensor(
            rng.integers(0, GLYPH_VOCAB, (batch, MAP_ROWS, MAP_COLS))
        ),
        "blstats": torch.as_tensor(rng.integers(0, 500, (batch, STATS_SIZE))),
        "inv_glyphs": torch.as_tensor(inv_glyphs),
        "inv_letters": torch.as_tensor(rng.integers(0, 128, (batch, 55))),
        "inv_oclasses": torch.as_tensor(rng.integers(0, 32, (batch, 55))),
        "message": torch.as_tensor(
            rng.integers(0, MESSAGE_SIZE, (batch, MESSAGE_SIZE))
        ),
        "tty_cursor": torch.as_tensor(rng.integers(0, 24, (batch, 2))),
        "misc": torch.as_tensor(rng.integers(0, 5, (batch, 3))),
    }
    if memory:
        obs["mem_glyph"] = torch.as_tensor(
            rng.integers(0, GLYPH_VOCAB, (batch, 21, 21))
        )
        obs["mem_visited"] = torch.as_tensor(rng.integers(0, 2, (batch, 21, 21)))
    return obs
