"""Direct PyTorch implementation of Soft Actor-Critic."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from meta_landing.algorithms.networks import GaussianPolicy, QNetwork, hard_update, soft_update
from meta_landing.paper_config import PAPER_PARAMS


@dataclass
class SACConfig:
    gamma: float = PAPER_PARAMS.discount
    tau: float = 0.005
    alpha: float = 0.2
    automatic_entropy_tuning: bool = True
    target_entropy: float | None = None
    actor_lr: float = PAPER_PARAMS.learning_rates[0]
    critic_lr: float = PAPER_PARAMS.learning_rates[1]
    alpha_lr: float = PAPER_PARAMS.learning_rates[2]
    batch_size: int = 256
    hidden_dim: int = 256
    device: str = "auto"


class SACAgent:
    """Minimal SAC agent with twin critics and optional learned entropy weight."""

    def __init__(self, obs_dim: int, action_dim: int, config: SACConfig | None = None) -> None:
        self.config = config or SACConfig()
        if self.config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.config.device)

        self.actor = GaussianPolicy(obs_dim, action_dim, self.config.hidden_dim).to(self.device)
        self.q1 = QNetwork(obs_dim, action_dim, self.config.hidden_dim).to(self.device)
        self.q2 = QNetwork(obs_dim, action_dim, self.config.hidden_dim).to(self.device)
        self.target_q1 = QNetwork(obs_dim, action_dim, self.config.hidden_dim).to(self.device)
        self.target_q2 = QNetwork(obs_dim, action_dim, self.config.hidden_dim).to(self.device)
        hard_update(self.q1, self.target_q1)
        hard_update(self.q2, self.target_q2)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.config.actor_lr)
        self.q1_opt = torch.optim.Adam(self.q1.parameters(), lr=self.config.critic_lr)
        self.q2_opt = torch.optim.Adam(self.q2.parameters(), lr=self.config.critic_lr)
        self.target_entropy = (
            float(self.config.target_entropy)
            if self.config.target_entropy is not None
            else -float(action_dim)
        )
        self.log_alpha: torch.Tensor | None = None
        self.alpha_opt: torch.optim.Optimizer | None = None
        if self.config.automatic_entropy_tuning:
            self.log_alpha = torch.tensor(
                np.log(self.config.alpha),
                dtype=torch.float32,
                device=self.device,
                requires_grad=True,
            )
            self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=self.config.alpha_lr)

    @property
    def alpha(self) -> torch.Tensor:
        if self.log_alpha is not None:
            return self.log_alpha.exp()
        return torch.tensor(self.config.alpha, dtype=torch.float32, device=self.device)

    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            if deterministic:
                action = self.actor.deterministic(obs_t)
            else:
                action, _ = self.actor.sample(obs_t)
        return action.squeeze(0).cpu().numpy()

    def update(self, replay_buffer) -> dict[str, float]:
        batch = replay_buffer.sample(self.config.batch_size)
        obs = torch.as_tensor(batch.obs, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch.actions, dtype=torch.float32, device=self.device)
        rewards = torch.as_tensor(batch.rewards, dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(batch.next_obs, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(batch.dones, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            next_actions, next_log_prob = self.actor.sample(next_obs)
            target_q = torch.min(
                self.target_q1(next_obs, next_actions),
                self.target_q2(next_obs, next_actions),
            )
            target = rewards + self.config.gamma * (1.0 - dones) * (target_q - self.alpha.detach() * next_log_prob)

        q1_loss = F.mse_loss(self.q1(obs, actions), target)
        q2_loss = F.mse_loss(self.q2(obs, actions), target)
        self.q1_opt.zero_grad()
        q1_loss.backward()
        self.q1_opt.step()
        self.q2_opt.zero_grad()
        q2_loss.backward()
        self.q2_opt.step()

        new_actions, log_prob = self.actor.sample(obs)
        actor_loss = (self.alpha.detach() * log_prob - torch.min(self.q1(obs, new_actions), self.q2(obs, new_actions))).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        alpha_loss = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        if self.log_alpha is not None and self.alpha_opt is not None:
            alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()

        soft_update(self.q1, self.target_q1, self.config.tau)
        soft_update(self.q2, self.target_q2, self.config.tau)

        return {
            "actor_loss": float(actor_loss.detach().cpu()),
            "q1_loss": float(q1_loss.detach().cpu()),
            "q2_loss": float(q2_loss.detach().cpu()),
            "alpha_loss": float(alpha_loss.detach().cpu()),
            "alpha": float(self.alpha.detach().cpu()),
        }

    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(self.config),
                "actor": self.actor.state_dict(),
                "q1": self.q1.state_dict(),
                "q2": self.q2.state_dict(),
                "log_alpha": None if self.log_alpha is None else self.log_alpha.detach().cpu(),
                "extra": extra or {},
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, obs_dim: int, action_dim: int, device: str = "cpu") -> "SACAgent":
        data = torch.load(path, map_location=device)
        config = SACConfig(**data["config"])
        config.device = device
        agent = cls(obs_dim, action_dim, config)
        agent.actor.load_state_dict(data["actor"])
        agent.q1.load_state_dict(data["q1"])
        agent.q2.load_state_dict(data["q2"])
        if agent.log_alpha is not None and data.get("log_alpha") is not None:
            agent.log_alpha.data.copy_(data["log_alpha"].to(agent.device))
        hard_update(agent.q1, agent.target_q1)
        hard_update(agent.q2, agent.target_q2)
        return agent
