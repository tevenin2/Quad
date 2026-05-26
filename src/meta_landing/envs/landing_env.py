"""Gymnasium environment for mobile-platform quadrotor landing.

This is the first modernized environment layer. It keeps the repository's
MuJoCo XML assets, but drives the high-level drone/platform states directly
so that algorithm work can start before a full motor-level controller exists.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from meta_landing.mujoco_loader import import_external_mujoco
from meta_landing.trajectories import PlatformTask, task_lookup, tasks_by_split

mujoco = import_external_mujoco()


@dataclass(frozen=True)
class LandingMetrics:
    distance: float
    horizontal_distance: float
    vertical_distance: float
    success: bool
    collision: bool


class DroneLandingEnv(gym.Env):
    """Simplified MuJoCo landing environment with paper-style tasks.

    Observation:
        [drone_pos(3), drone_vel(3), platform_pos(3), platform_vel(3),
         relative_pos(3), relative_vel(3), pitch, roll, yaw, previous_action(4)]

    Action:
        [vx, vy, vz, yaw_rate] normalized to [-1, 1].

    The paper outputs pitch, roll, yaw, and thrust. This first environment
    uses velocity-level commands to make the landing task trainable quickly
    with the existing XML. The later motor/attitude layer can keep the same
    task/reward/evaluation interface.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        task_name: str = "train_line_slow",
        task_split: str = "train",
        render_mode: str | None = None,
        frame_dt: float = 0.02,
        max_episode_steps: int = 500,
        success_radius_xy: float = 0.40,
        success_radius_z: float = 0.18,
        sample_task_on_reset: bool = False,
    ) -> None:
        super().__init__()
        self.repo_root = Path(__file__).resolve().parents[3]
        self.xml_path = self.repo_root / "mujoco" / "assets" / "Drone_ver_1.0" / "drone-v1.xml"
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        self.renderer: mujoco.Renderer | None = None
        self.render_mode = render_mode

        self.frame_dt = frame_dt
        self.max_episode_steps = max_episode_steps
        self.success_radius_xy = success_radius_xy
        self.success_radius_z = success_radius_z
        self.sample_task_on_reset = sample_task_on_reset
        self.task_split = task_split

        if task_name:
            self.task = task_lookup(task_name)
        else:
            self.task = tasks_by_split(task_split)[0]

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(25,), dtype=np.float32)

        self.max_speed = np.array([1.2, 1.2, 0.8, 1.0], dtype=np.float64)
        self.initial_drone_pos = np.array([-1.5, 0.0, 2.0], dtype=np.float64)
        self.drone_pos = self.initial_drone_pos.copy()
        self.drone_vel = np.zeros(3, dtype=np.float64)
        self.euler = np.zeros(3, dtype=np.float64)
        self.prev_action = np.zeros(4, dtype=np.float64)
        self.step_count = 0

    def set_task(self, task: PlatformTask | str) -> None:
        self.task = task_lookup(task) if isinstance(task, str) else task

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if options and "task_name" in options:
            self.set_task(str(options["task_name"]))
        elif self.sample_task_on_reset:
            candidates = tasks_by_split(self.task_split)  # type: ignore[arg-type]
            self.task = candidates[int(self.np_random.integers(0, len(candidates)))]

        jitter = np.zeros(3, dtype=np.float64)
        if options and options.get("randomize_start", False):
            jitter = self.np_random.uniform(low=[-0.15, -0.15, -0.05], high=[0.15, 0.15, 0.05])

        self.drone_pos = self.initial_drone_pos + jitter
        self.drone_vel = np.zeros(3, dtype=np.float64)
        self.euler = np.zeros(3, dtype=np.float64)
        self.prev_action = np.zeros(4, dtype=np.float64)
        self.step_count = 0
        self._sync_mujoco()
        return self._obs(), self._info()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float64)
        action = np.clip(action, self.action_space.low, self.action_space.high)
        command = action * self.max_speed

        self.drone_vel = command[:3]
        self.euler[2] += command[3] * self.frame_dt
        self.euler[1] = np.clip(-0.35 * command[0], -0.6, 0.6)
        self.euler[0] = np.clip(0.35 * command[1], -0.6, 0.6)
        self.drone_pos = self.drone_pos + self.drone_vel * self.frame_dt
        self.step_count += 1

        self._sync_mujoco()
        metrics = self._metrics()
        reward = self._reward(metrics, action)
        terminated = bool(metrics.success or metrics.collision or self.drone_pos[2] < 0.05)
        truncated = bool(self.step_count >= self.max_episode_steps)
        self.prev_action = action
        return self._obs(), reward, terminated, truncated, self._info(metrics)

    def render(self) -> np.ndarray:
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.renderer.update_scene(self.data, camera="Main_fixed_cam")
        return self.renderer.render()

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def _obs(self) -> np.ndarray:
        t = self.step_count * self.frame_dt
        platform_pos = np.array(self.task.position(t), dtype=np.float64)
        platform_vel = np.array(self.task.velocity(t), dtype=np.float64)
        rel_pos = platform_pos - self.drone_pos
        rel_vel = platform_vel - self.drone_vel
        obs = np.concatenate(
            [
                self.drone_pos,
                self.drone_vel,
                platform_pos,
                platform_vel,
                rel_pos,
                rel_vel,
                self.euler,
                self.prev_action,
            ]
        )
        return obs.astype(np.float32)

    def _reward(self, metrics: LandingMetrics, action: np.ndarray) -> float:
        action_delta = float(np.linalg.norm(action - self.prev_action))
        z_speed_penalty = abs(float(self.drone_vel[2])) if metrics.horizontal_distance < 0.4 else 0.0
        if metrics.success:
            return 200.0
        if metrics.collision:
            return -100.0
        if metrics.horizontal_distance < 0.4 and metrics.vertical_distance < 0.5:
            return 10.0 - 8.0 * metrics.distance - z_speed_penalty - 0.2 * action_delta
        return -3.0 * metrics.distance - 0.2 * action_delta

    def _metrics(self) -> LandingMetrics:
        t = self.step_count * self.frame_dt
        platform_pos = np.array(self.task.position(t), dtype=np.float64)
        rel = self.drone_pos - platform_pos
        horizontal = float(np.linalg.norm(rel[:2]))
        vertical = abs(float(rel[2]))
        distance = float(np.linalg.norm(rel))
        success = bool(horizontal <= self.success_radius_xy and vertical <= self.success_radius_z)
        collision = bool(horizontal <= 0.35 and self.drone_pos[2] < platform_pos[2] + 0.02 and not success)
        return LandingMetrics(distance, horizontal, vertical, success, collision)

    def _info(self, metrics: LandingMetrics | None = None) -> dict[str, Any]:
        metrics = metrics or self._metrics()
        return {
            "task_name": self.task.name,
            "task_split": self.task.split,
            "distance": metrics.distance,
            "horizontal_distance": metrics.horizontal_distance,
            "vertical_distance": metrics.vertical_distance,
            "success": metrics.success,
            "collision": metrics.collision,
        }

    def _sync_mujoco(self) -> None:
        qpos = self.data.qpos.copy()
        qvel = self.data.qvel.copy()
        t = self.step_count * self.frame_dt
        platform_pos = np.array(self.task.position(t), dtype=np.float64)
        platform_vel = np.array(self.task.velocity(t), dtype=np.float64)

        qpos[:3] = self.drone_pos - np.array([-1.5, 0.0, 2.0])
        qpos[3:6] = self.euler
        qpos[10:13] = platform_pos - np.array([-0.03, 0.0, 0.1])
        qvel[:3] = self.drone_vel
        qvel[3:6] = 0.0
        qvel[10:13] = platform_vel

        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        mujoco.mj_forward(self.model, self.data)
