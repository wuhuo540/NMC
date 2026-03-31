from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class ParametricMatrixFamily:
    n: int
    seed: int = 0
    stiffness: float = 2.5

    def __post_init__(self) -> None:
        g = torch.Generator().manual_seed(self.seed)
        self.A0 = torch.randn(self.n, self.n, generator=g)
        self.A1 = torch.randn(self.n, self.n, generator=g)
        self.A2 = torch.randn(self.n, self.n, generator=g)
        self.A3 = torch.randn(self.n, self.n, generator=g)

    def matrix(self, p: torch.Tensor) -> torch.Tensor:
        # p: [B, 1], domain [0,1]
        b = p.shape[0]
        p1 = p[:, 0].view(b, 1, 1)
        A = (
            self.A0
            + torch.sin(2 * math.pi * p1) * self.A1
            + torch.cos(2 * math.pi * p1) * self.A2
            + p1 * self.A3
        )
        I = torch.eye(self.n, device=p.device).unsqueeze(0).expand(b, -1, -1)
        return A.to(p.device) + self.stiffness * I


def sample_params(num: int, device: str = "cpu") -> torch.Tensor:
    return torch.rand(num, 1, device=device)
