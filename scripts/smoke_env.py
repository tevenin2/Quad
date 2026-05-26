#!/usr/bin/env python3
"""Run a short rollout in the modernized landing environment."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from meta_landing.envs import DroneLandingEnv


def heuristic_action(obs: np.ndarray) -> np.ndarray:
    rel_pos = obs[12:15]
    rel_vel = obs[15:18]
    cmd = 0.7 * rel_pos + 0.15 * rel_vel
    action = np.array([cmd[0], cmd[1], cmd[2], 0.0], dtype=np.float32)
    return np.clip(action, -1.0, 1.0)


def main() -> None:
    env = DroneLandingEnv(task_name="test_sine_shifted")
    obs, info = env.reset()
    total_reward = 0.0
    for step in range(500):
        obs, reward, terminated, truncated, info = env.step(heuristic_action(obs))
        total_reward += reward
        if terminated or truncated:
            break
    print(
        f"steps={step + 1} total_reward={total_reward:.2f} "
        f"success={info['success']} collision={info['collision']} "
        f"distance={info['distance']:.3f}"
    )
    env.close()


if __name__ == "__main__":
    main()

