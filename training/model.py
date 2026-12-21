"""The learned policy: a modality encoder, an optional GRU core, and a MoE head.

The same module is used for training and for exporting weights to the NumPy
implementation in inference.py. Keep the forward pass simple enough that the
two stay in exact agreement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from ascender.config import (
    ACTION_VOCAB,
    EMPTY_INV_GLYPH,
    GLYPH_VOCAB,
    MAP_COLS,
    MAP_ROWS,
    MESSAGE_SIZE,
    STATS_SIZE,
    ModelConfig,
    action_groups,
    allowed_actions,
)
from torch import nn
from torch.nn import functional as F


@dataclass
class StepOutput:
    logits: torch.Tensor
    value: torch.Tensor
    hidden: torch.Tensor | None
    aux_loss: torch.Tensor
    gate_probs: torch.Tensor


def _asinh(x: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.asinh(x / scale)


class MemoryEncoder(nn.Module):
    """Encodes the egocentric crop of the remembered level map."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        c1, c2 = cfg.memory_channels
        self.glyph_emb = nn.Embedding(GLYPH_VOCAB, cfg.memory_emb)
        self.conv = nn.Sequential(
            nn.Conv2d(cfg.memory_emb + 1, c1, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        pooled = cfg.memory_crop // 4
        self.fc = nn.Linear(c2 * pooled * pooled, cfg.memory_out)

    def forward(self, glyph: torch.Tensor, visited: torch.Tensor) -> torch.Tensor:
        x = self.glyph_emb(glyph.long().clamp(0, GLYPH_VOCAB - 1))
        x = torch.cat([x, visited.float().unsqueeze(-1)], dim=-1).permute(0, 3, 1, 2)
        x = self.conv(x)
        return F.relu(self.fc(x.flatten(1)))


class ObservationEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        c1, c2, c3 = cfg.map_channels
        self.glyph_emb = nn.Embedding(GLYPH_VOCAB, cfg.glyph_emb)
        self.map_conv = nn.Sequential(
            nn.Conv2d(cfg.glyph_emb, c1, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c2, c3, 3, padding=1),
            nn.ReLU(),
        )
        pooled_h, pooled_w = MAP_ROWS // 4, MAP_COLS // 4
        self.map_fc = nn.Linear(c3 * pooled_h * pooled_w, cfg.map_out)

        self.inv_glyph_emb = nn.Embedding(GLYPH_VOCAB, cfg.inv_glyph_emb)
        self.inv_letter_emb = nn.Embedding(128, cfg.inv_letter_emb)
        self.inv_oclass_emb = nn.Embedding(32, cfg.inv_oclass_emb)
        self.inv_fc = nn.Linear(
            cfg.inv_glyph_emb + cfg.inv_letter_emb + cfg.inv_oclass_emb, cfg.inv_out
        )

        self.msg_emb = nn.Embedding(MESSAGE_SIZE, cfg.msg_emb)
        self.msg_fc = nn.Linear(2 * cfg.msg_emb, cfg.msg_out)

        self.stats_norm = nn.LayerNorm(STATS_SIZE)
        self.stats_fc = nn.Linear(STATS_SIZE, cfg.stats_out)

        self.prev_action_emb = nn.Embedding(ACTION_VOCAB, cfg.prev_action_emb)

        self.memory = MemoryEncoder(cfg) if cfg.map_memory else None

        self.out_dim = (
            cfg.map_out
            + cfg.inv_out
            + cfg.msg_out
            + cfg.stats_out
            + cfg.prev_action_emb
            + 2  # cursor
            + 3  # misc
            + 1  # previous reward
            + 1  # previous action advanced the turn counter
            + (cfg.memory_out if cfg.map_memory else 0)
        )
        self.proj = nn.Linear(self.out_dim, cfg.hidden)

    def forward(
        self,
        obs: dict[str, torch.Tensor],
        prev_action: torch.Tensor,
        prev_reward: torch.Tensor,
        prev_turn: torch.Tensor,
    ) -> torch.Tensor:
        glyphs = obs["glyphs"].long().clamp_(0, GLYPH_VOCAB - 1)
        x = self.glyph_emb(glyphs).permute(0, 3, 1, 2)
        x = self.map_conv(x)
        map_feat = F.relu(self.map_fc(x.flatten(1)))

        inv_glyphs = obs["inv_glyphs"].long().clamp_(0, GLYPH_VOCAB - 1)
        inv_letters = obs["inv_letters"].long().clamp_(0, 127)
        inv_oclasses = obs["inv_oclasses"].long().clamp_(0, 31)
        inv_mask = (inv_glyphs != EMPTY_INV_GLYPH).float().unsqueeze(-1)
        inv = torch.cat(
            [
                self.inv_glyph_emb(inv_glyphs),
                self.inv_letter_emb(inv_letters),
                self.inv_oclass_emb(inv_oclasses),
            ],
            dim=-1,
        )
        inv = (inv * inv_mask).sum(1) / inv_mask.sum(1).clamp_min(1.0)
        inv_feat = F.relu(self.inv_fc(inv))

        message = obs["message"].long().clamp_(0, MESSAGE_SIZE - 1)
        msg_mask = (message != 0).float().unsqueeze(-1)
        emb = self.msg_emb(message)
        msg_mean = (emb * msg_mask).sum(1) / msg_mask.sum(1).clamp_min(1.0)
        msg_max = emb.max(1).values * (msg_mask.sum(1) > 0).float()
        msg_feat = F.relu(self.msg_fc(torch.cat([msg_mean, msg_max], dim=-1)))

        stats = _asinh(obs["blstats"].float(), 8.0)
        stats_feat = F.relu(self.stats_fc(self.stats_norm(stats)))

        cursor = obs["tty_cursor"].float() / torch.tensor(
            [24.0, 80.0], device=obs["tty_cursor"].device
        )
        misc = _asinh(obs["misc"].float(), 8.0)
        action_feat = self.prev_action_emb(
            prev_action.long().clamp_(0, ACTION_VOCAB - 1)
        )
        reward_feat = _asinh(prev_reward.float(), 8.0).unsqueeze(-1)
        turn_feat = prev_turn.float().unsqueeze(-1)

        parts = [
            map_feat,
            inv_feat,
            msg_feat,
            stats_feat,
            cursor,
            misc,
            action_feat,
            reward_feat,
            turn_feat,
        ]
        if self.memory is not None:
            parts.append(self.memory(obs["mem_glyph"], obs["mem_visited"]))
        return F.relu(self.proj(torch.cat(parts, dim=-1)))


class MixtureOfExperts(nn.Module):
    def __init__(self, hidden: int, n_experts: int, top_k: int, n_actions: int) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden, n_experts)
        self.experts = nn.ModuleList(
            nn.Sequential(
                nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_actions)
            )
            for _ in range(n_experts)
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gate_probs = torch.softmax(self.gate(x), dim=-1)
        top = torch.topk(gate_probs, min(self.top_k, self.n_experts), dim=-1)
        weights = top.values / top.values.sum(-1, keepdim=True).clamp_min(1e-9)
        expert_logits = torch.stack([expert(x) for expert in self.experts], dim=1)
        routing = torch.zeros_like(gate_probs).scatter(1, top.indices, weights)
        combined = (expert_logits * routing.unsqueeze(-1)).sum(1)
        # Switch-style load balancing: fraction routed times mean gate mass.
        routed = (routing > 0).float().mean(0)
        aux = (
            self.n_experts * (routed * gate_probs.mean(0)).sum()
            if self.n_experts > 1
            else gate_probs.sum() * 0.0
        )
        return combined, aux, gate_probs


class AscenderNet(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.hierarchical and not cfg.recurrent:
            raise ValueError("hierarchical policy requires recurrent=True")
        self.encoder = ObservationEncoder(cfg)
        if cfg.hierarchical:
            self.option_emb = nn.Embedding(cfg.n_options, cfg.option_emb)
            self.high_policy = nn.Linear(cfg.hidden, cfg.n_options)
            gru_input = cfg.hidden + cfg.option_emb
        else:
            self.option_emb = None
            self.high_policy = None
            gru_input = cfg.hidden
        if cfg.option_critic:
            if not cfg.hierarchical:
                raise ValueError("option_critic requires hierarchical=True")
            self.termination_head = nn.Linear(cfg.hidden, 1)
            self.manager_value = nn.Linear(cfg.hidden, 1)
        else:
            self.termination_head = None
            self.manager_value = None
        if cfg.aux_heads:
            self.aux_hp = nn.Linear(cfg.hidden, 1)
            self.aux_hunger = nn.Linear(cfg.hidden, 1)
            self.aux_death = nn.Linear(cfg.hidden, 1)
        else:
            self.aux_hp = self.aux_hunger = self.aux_death = None
        self.gru = nn.GRUCell(gru_input, cfg.hidden) if cfg.recurrent else None
        self.moe = MixtureOfExperts(cfg.hidden, cfg.n_experts, cfg.top_k, cfg.n_actions)
        self.value = nn.Sequential(
            nn.Linear(cfg.hidden, cfg.value_hidden),
            nn.ReLU(),
            nn.Linear(cfg.value_hidden, 1),
        )
        if cfg.factored_actions:
            groups, n_groups = action_groups()
            self.register_buffer(
                "group_ids", torch.tensor(groups, dtype=torch.long), persistent=False
            )
            self.group_head = nn.Linear(cfg.hidden, n_groups)
        else:
            self.group_head = None
        self.register_buffer(
            "action_mask",
            torch.tensor(allowed_actions(cfg.n_actions), dtype=torch.bool),
            persistent=True,
        )
        self.apply(self._init)

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, math.sqrt(2.0))
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    @property
    def hidden_size(self) -> int:
        return self.cfg.hidden

    def initial_hidden(self, batch: int, device: torch.device) -> torch.Tensor | None:
        if not self.cfg.recurrent:
            return None
        return torch.zeros(batch, self.cfg.hidden, device=device)

    def mask_logits(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.masked_fill(~self.action_mask, -1e9)

    def factor_logits(self, latent: torch.Tensor, within: torch.Tensor) -> torch.Tensor:
        """Hierarchical softmax over NLE's structural action groups.

        ``within`` are the flat action scores; each group is normalised over
        its own actions, so the joint log-prob is the group log-prob plus the
        within-group log-prob.
        """
        assert self.group_head is not None
        group_logp = torch.log_softmax(self.group_head(latent), dim=-1)
        factored = torch.empty_like(within)
        for group in range(group_logp.shape[-1]):
            mask = self.group_ids == group
            factored[:, mask] = torch.log_softmax(within[:, mask], dim=-1)
        return group_logp[:, self.group_ids] + factored

    def high_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        assert self.high_policy is not None
        return self.high_policy(hidden)

    def termination_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        assert self.termination_head is not None
        return self.termination_head(hidden).squeeze(-1)

    def manager_value_estimate(self, hidden: torch.Tensor) -> torch.Tensor:
        assert self.manager_value is not None
        return self.manager_value(hidden).squeeze(-1)

    def aux_outputs(
        self, latent: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.aux_hp is not None
        return (
            self.aux_hp(latent).squeeze(-1),
            self.aux_hunger(latent).squeeze(-1),
            self.aux_death(latent).squeeze(-1),
        )

    def forward_step(
        self,
        obs: dict[str, torch.Tensor],
        prev_action: torch.Tensor,
        prev_reward: torch.Tensor,
        prev_turn: torch.Tensor,
        hidden: torch.Tensor | None = None,
        option: torch.Tensor | None = None,
    ) -> StepOutput:
        features = self.encoder(obs, prev_action, prev_reward, prev_turn)
        if self.option_emb is not None:
            if option is None:
                raise ValueError("hierarchical policy requires an option index")
            features = torch.cat([features, self.option_emb(option.long())], dim=-1)
        if self.gru is not None and hidden is not None:
            hidden = self.gru(features, hidden)
            latent = hidden
        else:
            latent = features
        logits, aux, gate_probs = self.moe(latent)
        if self.group_head is not None:
            logits = self.factor_logits(latent, logits)
        logits = self.mask_logits(logits)
        value = self.value(latent).squeeze(-1)
        return StepOutput(logits, value, hidden, aux, gate_probs)

    def encode(
        self,
        obs: dict[str, torch.Tensor],
        prev_action,
        prev_reward,
        prev_turn,
    ) -> torch.Tensor:
        return self.encoder(obs, prev_action, prev_reward, prev_turn)
