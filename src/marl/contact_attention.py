"""Tokenized multi-contact attention encoder activating SelfAttentionBlock (Phase 5).

Builds permutation-invariant radar/friendly contact token sequences (B, N, D)
from active battlefield entities so policies genuinely attend over multiple threats.
"""

import numpy as np
import torch
import torch.nn as nn

from src.marl.networks import SelfAttentionBlock
from src.simulator.entities.base import SimEntity

CONTACT_TOKEN_DIM = 7  # [dx_norm, dy_norm, dz_norm, rel_speed, cos_hdg, sin_hdg, is_hostile]


def encode_contact_tokens(
    observer: SimEntity,
    others: list[SimEntity],
    max_tokens: int = 8,
    map_size_km: float = 50.0,
) -> np.ndarray:
    """Encode nearby entities into a fixed-size (max_tokens, CONTACT_TOKEN_DIM) array."""
    tokens = np.zeros((max_tokens, CONTACT_TOKEN_DIM), dtype=np.float32)
    scale = max(map_size_km, 1.0)
    alive_others = [o for o in others if o.is_alive() and o.entity_id != observer.entity_id]
    alive_others.sort(key=lambda o: float(np.linalg.norm(o.position[:2] - observer.position[:2])))

    for idx, other in enumerate(alive_others[:max_tokens]):
        dx = float(other.position[0] - observer.position[0]) / scale
        dy = float(other.position[1] - observer.position[1]) / scale
        dz = (float(other.position[2] - observer.position[2]) / 15.0) if len(other.position) > 2 else 0.0
        rel_spd = float(other.speed - observer.speed) / 900.0
        is_hostile = 1.0 if other.team != observer.team else 0.0
        tokens[idx] = np.array(
            [dx, dy, dz, rel_spd, float(np.cos(other.heading)), float(np.sin(other.heading)), is_hostile],
            dtype=np.float32,
        )
    return tokens


class TokenizedContactEncoder(nn.Module):
    """Multi-head self-attention encoder over variable-order contact token sequences."""

    def __init__(
        self,
        token_dim: int = CONTACT_TOKEN_DIM,
        embed_dim: int = 256,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(token_dim, embed_dim)
        self.attn = SelfAttentionBlock(embed_dim=embed_dim, num_heads=num_heads)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Process (B, N_contacts, token_dim) -> pooled permutation-invariant (B, embed_dim)."""
        emb = torch.tanh(self.proj(tokens))
        attended = self.attn(emb)
        # Mean pooling preserves exact permutation invariance across contact slot order
        return self.norm(attended.mean(dim=1))
