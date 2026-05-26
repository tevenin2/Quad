"""Replay buffers for direct RL and Meta-RL experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Batch:
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_obs: np.ndarray
    dones: np.ndarray
    task_ids: np.ndarray


class ReplayBuffer:
    def __init__(self, obs_dim: int, action_dim: int, capacity: int = 200_000) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)
        self.task_ids = np.zeros((capacity, 1), dtype=np.int64)
        self.position = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        task_id: int = 0,
    ) -> None:
        self.obs[self.position] = obs
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_obs[self.position] = next_obs
        self.dones[self.position] = float(done)
        self.task_ids[self.position] = task_id
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Batch:
        if self.size < batch_size:
            raise ValueError(f"Not enough samples: {self.size} < {batch_size}")
        indices = np.random.randint(0, self.size, size=batch_size)
        return Batch(
            obs=self.obs[indices],
            actions=self.actions[indices],
            rewards=self.rewards[indices],
            next_obs=self.next_obs[indices],
            dones=self.dones[indices],
            task_ids=self.task_ids[indices].reshape(-1),
        )

    def sample_context(self, task_ids: np.ndarray, context_size: int) -> np.ndarray:
        transition_dim = self.obs.shape[1] + self.actions.shape[1] + 1 + self.next_obs.shape[1]
        contexts = np.zeros((len(task_ids), context_size, transition_dim), dtype=np.float32)
        all_indices = np.arange(self.size)
        for row, task_id in enumerate(task_ids):
            task_indices = all_indices[self.task_ids[: self.size, 0] == task_id]
            if len(task_indices) == 0:
                task_indices = all_indices
            replace = len(task_indices) < context_size
            sampled = np.random.choice(task_indices, size=context_size, replace=replace)
            contexts[row] = np.concatenate(
                [
                    self.obs[sampled],
                    self.actions[sampled],
                    self.rewards[sampled],
                    self.next_obs[sampled],
                ],
                axis=1,
            )
        return contexts

    def __len__(self) -> int:
        return self.size

