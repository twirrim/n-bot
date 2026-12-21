"""Architecture constants shared by the PyTorch model and the NumPy inference.

Both implementations must agree on every number here; the parity test in
tests/test_inference_parity.py is what keeps them honest.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache

GLYPH_VOCAB = 6000  # nle.nethack.MAX_GLYPH is 5976 in the pinned NLE
EMPTY_INV_GLYPH = 5976
MAP_ROWS, MAP_COLS = 21, 79
STATS_SIZE = 27
INV_SIZE = 55
MESSAGE_SIZE = 256
ACTION_VOCAB = 122  # 121 NLE actions + "no previous action"

# QUIT, SAVE and SHELL end or suspend the game instead of playing it. Masking
# them is an interface-safety rule, not a gameplay policy.
FORBIDDEN_ACTIONS = (65, 74, 85)


@lru_cache(maxsize=1)
def action_groups() -> tuple[tuple[int, ...], int]:
    """Structural group id per NLE action, from NLE's own action classes.

    Groups are interface structure (movement, command, text reply, ...), not
    gameplay semantics: no group is assigned a meaning by hand. Returns
    ``(group_id_per_action, n_groups)``.
    """
    import nle.nethack as nh

    classes = (
        nh.CompassDirection,
        nh.CompassDirectionLonger,
        nh.MiscDirection,
        nh.MiscAction,
        nh.Command,
        nh.TextCharacters,
    )
    groups: list[int] = []
    for action in nh.ACTIONS:
        for index, cls in enumerate(classes):
            if isinstance(action, cls):
                groups.append(index)
                break
        else:
            raise RuntimeError(f"unclassified NLE action: {action!r}")
    return tuple(groups), len(classes)


def allowed_actions(n_actions: int = 121) -> list[bool]:
    mask = [True] * n_actions
    for index in FORBIDDEN_ACTIONS:
        if index < n_actions:
            mask[index] = False
    return mask


@dataclass(frozen=True)
class ModelConfig:
    map_channels: tuple[int, int, int] = (16, 32, 32)
    map_out: int = 128
    glyph_emb: int = 16
    inv_glyph_emb: int = 16
    inv_letter_emb: int = 8
    inv_oclass_emb: int = 8
    inv_out: int = 64
    msg_emb: int = 16
    msg_out: int = 32
    stats_out: int = 64
    prev_action_emb: int = 8
    hidden: int = 256
    recurrent: bool = True
    n_experts: int = 1
    top_k: int = 1
    n_actions: int = 121
    value_hidden: int = 128
    # Hierarchical policy: every ``option_length`` steps the high-level head
    # picks one of ``n_options`` latent options from the recurrent state and
    # the low-level policy is conditioned on its embedding. Fixed-length
    # options for now; a learned termination head is a later experiment.
    hierarchical: bool = False
    n_options: int = 8
    option_length: int = 16
    option_emb: int = 32
    # Factor the 121-way action distribution into NLE's structural action
    # groups (hierarchical softmax: p(group) * p(action | group)).
    factored_actions: bool = False
    # Option-critic v2: learned option termination plus a manager value head.
    option_critic: bool = False
    min_option_length: int = 1
    # Auxiliary self-supervised heads on the latent: HP fraction, hunger state
    # and "death within aux_death_horizon steps". Predictions only.
    aux_heads: bool = False
    aux_death_horizon: int = 100
    # Explicit per-level map memory (remembered glyphs + visited mask around
    # the player) fed to the encoder as an extra modality.
    map_memory: bool = False
    memory_crop: int = 21
    memory_emb: int = 16
    memory_out: int = 128
    memory_channels: tuple[int, int] = (32, 32)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ModelConfig:
        data = dict(data)
        data["map_channels"] = tuple(data.get("map_channels", cls.map_channels))
        data["memory_channels"] = tuple(
            data.get("memory_channels", cls.memory_channels)
        )
        return cls(**data)
