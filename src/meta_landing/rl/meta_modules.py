"""Neural modules used by the paper-style Meta-RL implementation."""

from __future__ import annotations

import torch
from torch import nn


class ContextEncoder(nn.Module):
    """Probabilistic encoder q(z | c) for transition context.

    Input shape:
        batch x context_steps x transition_dim

    Output:
        mean, log_std for a Gaussian latent task variable.
    """

    def __init__(self, transition_dim: int, latent_dim: int = 10, hidden_dim: int = 128) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.net = nn.Sequential(
            nn.Linear(transition_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * latent_dim),
        )

    def forward(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if context.ndim != 3:
            raise ValueError("context must have shape [batch, context_steps, transition_dim]")
        factors = self.net(context)
        mean_factors, log_std_factors = factors.chunk(2, dim=-1)
        log_var_factors = 2.0 * log_std_factors.clamp(-5.0, 2.0)

        precision = torch.exp(-log_var_factors)
        precision_sum = precision.sum(dim=1).clamp_min(1e-6)
        mean = (mean_factors * precision).sum(dim=1) / precision_sum
        var = 1.0 / precision_sum
        log_std = 0.5 * torch.log(var).clamp(-10.0, 2.0)
        return mean, log_std

    def sample(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self(context)
        std = log_std.exp()
        eps = torch.randn_like(std)
        return mean + eps * std, mean, log_std

    @staticmethod
    def kl_to_unit_gaussian(mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
        var = torch.exp(2.0 * log_std)
        return 0.5 * torch.sum(var + mean.pow(2) - 1.0 - torch.log(var), dim=-1).mean()


class AdapterNetwork(nn.Module):
    """Predict task-specific policy output-layer parameters from context."""

    def __init__(
        self,
        transition_dim: int,
        shared_feature_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.shared_feature_dim = shared_feature_dim
        self.action_dim = action_dim
        self.target_dim = action_dim * shared_feature_dim + action_dim
        self.net = nn.Sequential(
            nn.Linear(transition_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.target_dim),
        )

    def forward(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if context.ndim != 3:
            raise ValueError("context must have shape [batch, context_steps, transition_dim]")
        pooled = context.mean(dim=1)
        flat = self.net(pooled)
        weight_size = self.action_dim * self.shared_feature_dim
        weight = flat[:, :weight_size].reshape(-1, self.action_dim, self.shared_feature_dim)
        bias = flat[:, weight_size:].reshape(-1, self.action_dim)
        return weight, bias

