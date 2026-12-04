"""A small FP32 projection; no protein or DNA backbone is loaded here."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class FrozenFeatureHead(nn.Module):
    def __init__(self, input_dim, config):
        super().__init__()
        if isinstance(input_dim, bool) or not isinstance(input_dim, int) or input_dim <= 0:
            raise ValueError("input_dim must be a positive integer")
        self.mode = config.mode
        self.device = torch.device(config.device)
        self.hidden_size = input_dim
        self.projection_dim = input_dim if self.mode == "frozen" else config.projection_dim
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self.head = (nn.Linear(input_dim, self.projection_dim, bias=False, dtype=torch.float32)
                         if self.mode == "head" else nn.Identity())
        self.to(self.device)
        self.metadata = {
            "architecture": "frozen_esm_feature_head_v1", "mode": self.mode,
            "pooling": config.pooling, "input_dim": input_dim,
            "embedding_dim": self.projection_dim, "dtype": "float32",
            "projection": "linear_without_bias" if self.mode == "head" else "identity",
            "normalization": "L2_before_projection_and_after_projection", "seed": config.seed,
        }

    def project(self, base):
        base = base.to(device=self.device, dtype=torch.float32)
        if base.ndim not in {1, 2} or base.shape[-1] != self.hidden_size:
            raise ValueError("Frozen vector dimension differs from projection input")
        if not torch.isfinite(base).all() or torch.any(torch.linalg.vector_norm(base, dim=-1) == 0):
            raise ValueError("Frozen vectors must be finite and nonzero")
        output = self.head(F.normalize(base, dim=-1))
        if not torch.isfinite(output).all() or torch.any(torch.linalg.vector_norm(output, dim=-1) == 0):
            raise ValueError("Projection produced a non-finite or zero vector")
        return F.normalize(output, dim=-1)

    def trainable_state(self):
        return {key: value.detach().cpu().clone() for key, value in self.state_dict().items()}

    def load_trainable_state(self, state):
        self.load_state_dict(state, strict=True)
        if any(not torch.isfinite(value).all() for value in self.state_dict().values()):
            raise ValueError("Checkpoint contains non-finite projection weights")
