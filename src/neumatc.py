from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import torch
from torch import nn


class Sine(nn.Module):
    def __init__(self, omega: float = 1.0) -> None:
        super().__init__()
        self.omega = omega

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega * x)


class MLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 128,
        layers: int = 3,
        omega: float = 8.0,
    ) -> None:
        super().__init__()
        mods = []
        cur = in_dim
        for _ in range(layers - 1):
            mods += [nn.Linear(cur, hidden_dim), Sine(omega)]
            cur = hidden_dim
        mods.append(nn.Linear(cur, out_dim))
        self.net = nn.Sequential(*mods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NeuMatC(nn.Module):
    """Low-rank continuous mapping: vec(Y(p)) = C @ phi(p)."""

    def __init__(
        self,
        p_dim: int,
        out_shape: Tuple[int, ...],
        latent_dim: int = 16,
        hidden_dim: int = 128,
        layers: int = 3,
        omega: float = 8.0,
    ) -> None:
        super().__init__()
        self.out_shape = out_shape
        self.out_dim = 1
        for d in out_shape:
            self.out_dim *= d
        self.phi = MLP(p_dim, latent_dim, hidden_dim=hidden_dim, layers=layers, omega=omega)
        self.C = nn.Parameter(torch.randn(self.out_dim, latent_dim) * 0.02)

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        # p: [B, p_dim]
        feat = self.phi(p)  # [B, d]
        out = feat @ self.C.T  # [B, out_dim]
        return out.view(p.shape[0], *self.out_shape)


@dataclass
class AdaptiveSamplingConfig:
    threshold: float = 1e-2
    tolerance: float = 0.15
    add_topk: int = 16
    candidate_size: int = 256


def adaptive_refine(
    collocation_p: torch.Tensor,
    residual_fn: Callable[[torch.Tensor], torch.Tensor],
    sample_param_fn: Callable[[int], torch.Tensor],
    cfg: AdaptiveSamplingConfig,
) -> torch.Tensor:
    with torch.no_grad():
        cand = sample_param_fn(cfg.candidate_size).to(collocation_p.device)
        scores = residual_fn(cand)
        failed = scores > cfg.threshold
        failure_prob = failed.float().mean().item()
        if failure_prob <= cfg.tolerance:
            return collocation_p
        topk = min(cfg.add_topk, cand.shape[0])
        idx = torch.topk(scores, k=topk, largest=True).indices
        add_points = cand[idx]
    return torch.cat([collocation_p, add_points], dim=0)
