"""Paper-style quadrotor landing environment.

This environment is intentionally small enough to study. It uses the original
MuJoCo mesh/XML for visualization, while the state transition is an explicit
attitude/thrust model that mirrors the paper's action space:

    action = [pitch_d, roll_d, yaw_rate_d, thrust_d]

The goal is not to be a high-fidelity flight controller yet. The goal is to
make the paper's MDP, reward, train/test task split, and Meta-RL adaptation
mechanism visible in code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from meta_landing.mujoco_loader import import_external_mujoco
from meta_landing.paper_config import PAPER_PARAMS, PaperSystemParameters, scale_range_to_unit, scale_unit_to_range
from meta_landing.trajectories import PlatformTask, task_lookup, tasks_by_split

mujoco = import_external_mujoco()

CURRICULUM_FAMILIES = {
    "line": {"line"},
    "line_sine": {"line", "sine"},
    "line_sine_arc": {"line", "sine", "arc"},
    "all": {"line", "sine", "arc", "zigzag"},
}


@dataclass(frozen=True)
class PaperLandingMetrics:
    distance: float
    horizontal_distance: float
    vertical_distance: float
    relative_horizontal_speed: float
    relative_vertical_speed: float
    success: bool
    collision: bool
    close_to_platform: bool


class PaperLandingEnv(gym.Env):
    """Gymnasium environment with the paper's observation/action semantics."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        task_name: str = "train_line_slow",
        task_split: str = "train",
        sample_task_on_reset: bool = False,
        frame_dt: float = 1.0 / PAPER_PARAMS.training_frequency_hz,
        max_episode_steps: int | None = None,
        observation_mode: str = "paper",
        control_mode: str = "raw",
        residual_scale: float = 0.15,
        reward_mode: str = "paper",
        curriculum_level: str = "all",
        task_names: tuple[str, ...] | list[str] | None = None,
        randomize_start_on_reset: bool = False,
        success_mode: str = "strict",
        start_mode: str = "fixed",
        start_offset: tuple[float, float, float] | list[float] | str | None = None,
        task_speed_scale: float = 1.0,
        attitude_scale: float = 1.0,
        params: PaperSystemParameters = PAPER_PARAMS,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.repo_root = Path(__file__).resolve().parents[3]
        self.xml_path = self.repo_root / "mujoco" / "assets" / "Drone_ver_1.0" / "drone-v1.xml"
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        self.renderer: mujoco.Renderer | None = None
        self.render_mode = render_mode

        self.task_split = task_split
        self.sample_task_on_reset = sample_task_on_reset
        self.task = task_lookup(task_name) if task_name else tasks_by_split(task_split)[0]
        self.params = params
        self.observation_mode = observation_mode
        if self.observation_mode not in {"paper", "extended"}:
            raise ValueError("observation_mode must be 'paper' or 'extended'")
        self.control_mode = control_mode
        if self.control_mode not in {"raw", "residual", "velocity", "cascade"}:
            raise ValueError("control_mode must be 'raw', 'residual', 'velocity', or 'cascade'")
        self.residual_scale = float(residual_scale)
        self.reward_mode = reward_mode
        if self.reward_mode not in {"paper", "paper_shaped", "shaped", "thesis", "touchdown"}:
            raise ValueError("reward_mode must be 'paper', 'paper_shaped', 'shaped', 'thesis', or 'touchdown'")
        self.curriculum_level = curriculum_level
        if self.curriculum_level not in CURRICULUM_FAMILIES:
            raise ValueError(f"curriculum_level must be one of {sorted(CURRICULUM_FAMILIES)}")
        self.allowed_task_names = tuple(task_names or ())
        self.randomize_start_on_reset = randomize_start_on_reset
        self.success_mode = success_mode
        if self.success_mode not in {"strict", "precision", "landing_zone", "practical", "landing", "settled"}:
            raise ValueError(
                "success_mode must be 'strict', 'precision', 'landing_zone', 'practical', 'landing', or 'settled'"
            )
        self.start_mode = start_mode
        if self.start_mode not in {"fixed", "near_platform"}:
            raise ValueError("start_mode must be 'fixed' or 'near_platform'")
        self.start_offset = self._parse_start_offset(start_offset)
        self.task_speed_scale = float(task_speed_scale)
        if self.task_speed_scale <= 0.0:
            raise ValueError("task_speed_scale must be positive")
        self.attitude_scale = float(attitude_scale)
        if self.attitude_scale <= 0.0:
            raise ValueError("attitude_scale must be positive")

        self.frame_dt = frame_dt
        self.max_episode_steps = max_episode_steps or int(round(self.task.duration / self.frame_dt))
        self.workspace_x, self.workspace_y, self.workspace_z = self.params.workspace_size

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        obs_dim = 9 if self.observation_mode == "paper" else 25
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self.mass = self.params.mass
        self.gravity = self.params.gravity
        self.inertia = np.array(self.params.inertia, dtype=np.float64)
        self.max_pitch = self.params.pitch_limit * self.attitude_scale
        self.max_roll = self.params.roll_limit * self.attitude_scale
        self.max_yaw_rate = self.params.yaw_rate_limit
        self.thrust_min = self.params.thrust_min
        self.thrust_max = self.params.thrust_max
        self.strict_threshold = np.array(self.params.close_threshold, dtype=np.float64)
        board_x, board_y, _ = self.params.landing_board_size
        self.precision_threshold = np.array([0.25, 0.20, 0.18], dtype=np.float64)
        self.landing_zone_threshold = np.array([board_x / 2.0, board_y / 2.0, 0.25], dtype=np.float64)
        self.practical_threshold = np.array([board_x / 2.0, board_y / 2.0, 0.30], dtype=np.float64)
        self.landing_threshold = np.array([board_x / 2.0, board_y / 2.0, 0.12], dtype=np.float64)
        self.settled_threshold = np.array([board_x / 2.0, board_y / 2.0, 0.08], dtype=np.float64)
        self.close_threshold = self.strict_threshold.copy()
        self.drag = 0.22
        self.vertical_drag = 0.18
        self.attitude_response = 7.5

        self.initial_drone_pos = np.array([-1.5, 0.0, 2.0], dtype=np.float64)
        self.drone_pos = self.initial_drone_pos.copy()
        self.drone_vel = np.zeros(3, dtype=np.float64)
        self.euler = np.zeros(3, dtype=np.float64)
        self.euler_rate = np.zeros(3, dtype=np.float64)
        self.thrust_actual = self.mass * self.gravity
        self.prev_action = np.zeros(4, dtype=np.float64)
        self.prev_relative_horizontal_speed = 0.0
        self.prev_distance = 0.0
        self.prev_horizontal_distance = 0.0
        self.prev_vertical_distance = 0.0
        self.step_count = 0

    def set_task(self, task: PlatformTask | str) -> None:
        self.task = task_lookup(task) if isinstance(task, str) else task

    def set_curriculum_level(self, level: str) -> None:
        if level not in CURRICULUM_FAMILIES:
            raise ValueError(f"curriculum_level must be one of {sorted(CURRICULUM_FAMILIES)}")
        self.curriculum_level = level

    def _task_candidates(self) -> list[PlatformTask]:
        tasks = tasks_by_split(self.task_split)  # type: ignore[arg-type]
        allowed = CURRICULUM_FAMILIES[self.curriculum_level]
        candidates = [task for task in tasks if task.family in allowed]
        if self.allowed_task_names:
            allowed_names = set(self.allowed_task_names)
            candidates = [task for task in candidates if task.name in allowed_names]
        if not candidates:
            raise RuntimeError("No training tasks selected for PaperLandingEnv")
        return candidates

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
            candidates = self._task_candidates()
            self.task = candidates[int(self.np_random.integers(0, len(candidates)))]

        self.step_count = 0
        start_jitter = np.zeros(3, dtype=np.float64)
        randomize_start = self.randomize_start_on_reset or bool(options and options.get("randomize_start", False))
        if randomize_start:
            if self.start_mode == "near_platform":
                start_jitter = self.np_random.uniform(low=[-0.12, -0.12, -0.05], high=[0.12, 0.12, 0.05])
            else:
                start_jitter = self.np_random.uniform(low=[-0.25, -0.25, -0.10], high=[0.25, 0.25, 0.10])

        if self.start_mode == "near_platform":
            platform_pos = self._platform_position()
            self.drone_pos = platform_pos + self.start_offset + start_jitter
        else:
            self.drone_pos = self.initial_drone_pos + start_jitter
        self.drone_vel = np.zeros(3, dtype=np.float64)
        self.euler = np.zeros(3, dtype=np.float64)
        self.euler_rate = np.zeros(3, dtype=np.float64)
        self.thrust_actual = self.mass * self.gravity
        self.prev_action = np.zeros(4, dtype=np.float64)
        platform_vel = self._platform_velocity()
        self.prev_relative_horizontal_speed = float(np.linalg.norm((self.drone_vel - platform_vel)[:2]))
        metrics = self._metrics()
        self.prev_distance = metrics.distance
        self.prev_horizontal_distance = metrics.horizontal_distance
        self.prev_vertical_distance = metrics.vertical_distance
        self._sync_mujoco()
        return self._obs(), self._info()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float64)
        action = np.clip(action, self.action_space.low, self.action_space.high)
        policy_action = action.copy()
        if self.control_mode == "residual":
            base_action = self.heuristic_action(self._obs()).astype(np.float64)
            action = np.clip(base_action + self.residual_scale * policy_action, -1.0, 1.0)

        if self.control_mode == "velocity":
            command = action * np.array([1.15, 1.15, 0.65, self.max_yaw_rate], dtype=np.float64)
            self.drone_vel = command[:3]
            self.euler[1] = np.clip(-0.25 * command[0], -0.35, 0.35)
            self.euler[0] = np.clip(0.25 * command[1], -0.35, 0.35)
            self.euler[2] += command[3] * self.frame_dt
            self.drone_pos = self.drone_pos + self.drone_vel * self.frame_dt
            self.drone_pos[2] = max(self.drone_pos[2], 0.0)
            self.step_count += 1
            self._sync_mujoco()
            metrics = self._metrics()
            reward = self._reward(metrics, action)
            half_x = self.workspace_x / 2.0
            half_y = self.workspace_y / 2.0
            out_of_bounds = bool(
                abs(self.drone_pos[0]) > half_x
                or abs(self.drone_pos[1]) > half_y
                or self.drone_pos[2] > self.workspace_z
            )
            terminated = bool(metrics.success or metrics.collision or self.drone_pos[2] <= 0.02 or out_of_bounds)
            truncated = bool(self.step_count >= self.max_episode_steps)
            self.prev_action = action
            return self._obs(), reward, terminated, truncated, self._info(metrics)

        if self.control_mode == "cascade":
            self._step_cascade(action)
            self.step_count += 1
            self._sync_mujoco()
            metrics = self._metrics()
            reward = self._reward(metrics, action)
            half_x = self.workspace_x / 2.0
            half_y = self.workspace_y / 2.0
            out_of_bounds = bool(
                abs(self.drone_pos[0]) > half_x
                or abs(self.drone_pos[1]) > half_y
                or self.drone_pos[2] > self.workspace_z
            )
            terminated = bool(metrics.success or metrics.collision or self.drone_pos[2] <= 0.02 or out_of_bounds)
            truncated = bool(self.step_count >= self.max_episode_steps)
            self.prev_action = action
            return self._obs(), reward, terminated, truncated, self._info(metrics)

        pitch_d, roll_d, yaw_rate_d, thrust_d = self._physical_action(action)

        alpha = np.clip(self.attitude_response * self.frame_dt, 0.0, 1.0)
        self.euler[1] = (1.0 - alpha) * self.euler[1] + alpha * pitch_d
        self.euler[0] = (1.0 - alpha) * self.euler[0] + alpha * roll_d
        self.euler[2] += yaw_rate_d * self.frame_dt

        thrust_accel = thrust_d / self.mass
        ax = thrust_accel * np.sin(self.euler[1]) - self.drag * self.drone_vel[0]
        ay = -thrust_accel * np.sin(self.euler[0]) - self.drag * self.drone_vel[1]
        az = thrust_accel * np.cos(self.euler[0]) * np.cos(self.euler[1]) - self.gravity
        az -= self.vertical_drag * self.drone_vel[2]
        acceleration = np.array([ax, ay, az], dtype=np.float64)

        self.drone_vel = self.drone_vel + acceleration * self.frame_dt
        self.drone_vel = np.clip(self.drone_vel, [-3.0, -3.0, -2.0], [3.0, 3.0, 2.0])
        self.drone_pos = self.drone_pos + self.drone_vel * self.frame_dt
        self.drone_pos[2] = max(self.drone_pos[2], 0.0)
        self.step_count += 1

        self._sync_mujoco()
        metrics = self._metrics()
        reward = self._reward(metrics, action)
        half_x = self.workspace_x / 2.0
        half_y = self.workspace_y / 2.0
        out_of_bounds = bool(
            abs(self.drone_pos[0]) > half_x
            or abs(self.drone_pos[1]) > half_y
            or self.drone_pos[2] > self.workspace_z
        )
        terminated = bool(metrics.success or metrics.collision or self.drone_pos[2] <= 0.02 or out_of_bounds)
        truncated = bool(self.step_count >= self.max_episode_steps)
        self.prev_action = action
        return self._obs(), reward, terminated, truncated, self._info(metrics)

    def _step_cascade(self, action: np.ndarray) -> None:
        """Integrate a paper-like attitude/thrust command through a low-level loop.

        The policy action is still the paper action:
        [pitch_d, roll_d, yaw_rate_d, thrust_d].
        This block only changes how the command is realized internally. It
        approximates the cascaded attitude/thrust response that a Gazebo/RotorS
        setup would normally provide below the RL policy.
        """

        pitch_d, roll_d, yaw_rate_d, thrust_d = self._physical_action(action)
        dt = self.frame_dt

        attitude_kp = 42.0
        attitude_kd = 11.0
        rate_limit = 3.2
        roll_acc = attitude_kp * (roll_d - self.euler[0]) - attitude_kd * self.euler_rate[0]
        pitch_acc = attitude_kp * (pitch_d - self.euler[1]) - attitude_kd * self.euler_rate[1]
        self.euler_rate[0] = np.clip(self.euler_rate[0] + roll_acc * dt, -rate_limit, rate_limit)
        self.euler_rate[1] = np.clip(self.euler_rate[1] + pitch_acc * dt, -rate_limit, rate_limit)
        self.euler_rate[2] = yaw_rate_d
        self.euler[0] = np.clip(self.euler[0] + self.euler_rate[0] * dt, -self.max_roll, self.max_roll)
        self.euler[1] = np.clip(self.euler[1] + self.euler_rate[1] * dt, -self.max_pitch, self.max_pitch)
        self.euler[2] += yaw_rate_d * dt

        thrust_tau = 0.10
        thrust_alpha = np.clip(dt / thrust_tau, 0.0, 1.0)
        self.thrust_actual = (1.0 - thrust_alpha) * self.thrust_actual + thrust_alpha * thrust_d

        roll, pitch, yaw = self.euler
        sin_r, cos_r = np.sin(roll), np.cos(roll)
        sin_p, cos_p = np.sin(pitch), np.cos(pitch)
        sin_y, cos_y = np.sin(yaw), np.cos(yaw)
        body_z_world = np.array(
            [
                cos_y * sin_p * cos_r + sin_y * sin_r,
                sin_y * sin_p * cos_r - cos_y * sin_r,
                cos_p * cos_r,
            ],
            dtype=np.float64,
        )
        acceleration = (self.thrust_actual / self.mass) * body_z_world
        acceleration[2] -= self.gravity
        acceleration[:2] -= 0.16 * self.drone_vel[:2]
        acceleration[2] -= 0.13 * self.drone_vel[2]

        self.drone_vel = self.drone_vel + acceleration * dt
        self.drone_vel = np.clip(self.drone_vel, [-4.0, -4.0, -2.5], [4.0, 4.0, 2.0])
        self.drone_pos = self.drone_pos + self.drone_vel * dt
        self.drone_pos[2] = max(self.drone_pos[2], 0.0)

    def render(self) -> np.ndarray:
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.renderer.update_scene(self.data, camera="Main_fixed_cam")
        return self.renderer.render()

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def heuristic_action(self, obs: np.ndarray) -> np.ndarray:
        """A transparent controller used only as a sanity-check baseline."""

        platform_pos = self._platform_position()
        platform_vel = self._platform_velocity()
        rel_pos = platform_pos - self.drone_pos
        rel_vel = platform_vel - self.drone_vel
        horizontal_distance = float(np.linalg.norm(rel_pos[:2]))

        # Track first, then descend. The paper threshold is tight enough that
        # descending at the maximum rate before the horizontal error is small
        # causes ground contact just outside the landing window.
        target_clearance = np.clip(0.20 + 0.75 * horizontal_distance, 0.10, 1.75)
        target_z = platform_pos[2] + target_clearance
        desired_ax = 1.65 * rel_pos[0] + 1.05 * rel_vel[0]
        desired_ay = 1.65 * rel_pos[1] + 1.05 * rel_vel[1]
        desired_az = 1.8 * (target_z - self.drone_pos[2]) - 0.95 * self.drone_vel[2]
        if horizontal_distance < 0.22:
            desired_ax = 1.1 * rel_pos[0] + 0.8 * rel_vel[0]
            desired_ay = 1.1 * rel_pos[1] + 0.8 * rel_vel[1]
            desired_az = 2.8 * rel_pos[2] - 1.4 * self.drone_vel[2]
        else:
            desired_az = max(desired_az, -0.15)

        if self.control_mode == "velocity":
            desired_vel = platform_vel + np.array(
                [
                    0.9 * rel_pos[0],
                    0.9 * rel_pos[1],
                    1.2 * rel_pos[2],
                ],
                dtype=np.float64,
            )
            return np.clip(
                np.array([desired_vel[0] / 1.15, desired_vel[1] / 1.15, desired_vel[2] / 0.65, 0.0], dtype=np.float32),
                -1.0,
                1.0,
            )

        pitch = np.clip(desired_ax / self.gravity / self.max_pitch, -1.0, 1.0)
        roll = np.clip(-desired_ay / self.gravity / self.max_roll, -1.0, 1.0)
        desired_thrust = self.mass * (self.gravity + desired_az)
        thrust = np.clip(scale_range_to_unit(desired_thrust, self.thrust_min, self.thrust_max), -1.0, 1.0)
        return np.array([pitch, roll, 0.0, thrust], dtype=np.float32)

    def _obs(self) -> np.ndarray:
        platform_pos = self._platform_position()
        platform_vel = self._platform_velocity()
        if self.observation_mode == "paper":
            return np.concatenate([self.drone_pos, self.drone_vel, platform_pos]).astype(np.float32)
        rel_pos = platform_pos - self.drone_pos
        rel_vel = platform_vel - self.drone_vel
        return np.concatenate(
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
        ).astype(np.float32)

    def _reward(self, metrics: PaperLandingMetrics, action: np.ndarray) -> float:
        platform_vel = self._platform_velocity()
        relative_horizontal_speed = float(np.linalg.norm((self.drone_vel - platform_vel)[:2]))
        relative_vertical_speed = abs(float((self.drone_vel - platform_vel)[2]))
        speed_delta = abs(relative_horizontal_speed - self.prev_relative_horizontal_speed)
        self.prev_relative_horizontal_speed = relative_horizontal_speed

        if self.reward_mode == "paper":
            if metrics.close_to_platform:
                reward = (
                    self.params.reward_c1
                    - self.params.reward_c2 * metrics.distance
                    - abs(float(self.drone_vel[2]))
                    - speed_delta
                )
            else:
                reward = -self.params.reward_c3 * metrics.distance - speed_delta
        elif self.reward_mode == "paper_shaped":
            progress = self.prev_distance - metrics.distance
            horizontal_progress = self.prev_horizontal_distance - metrics.horizontal_distance
            vertical_progress = self.prev_vertical_distance - metrics.vertical_distance
            action_smoothness = float(np.linalg.norm(action - self.prev_action))
            action_energy = float(np.linalg.norm(action))
            rel_z = float(self.drone_pos[2] - self._platform_position()[2])
            target_clearance = np.clip(0.07 + 0.45 * metrics.horizontal_distance, 0.07, 1.20)
            clearance_error = abs(max(rel_z, 0.0) - target_clearance)
            high_above_target = max(0.0, rel_z - target_clearance)
            premature_descent = max(0.0, 0.16 - rel_z) if metrics.horizontal_distance > 0.45 else 0.0

            reward = (
                self._paper_reward(metrics, speed_delta)
                + 24.0 * progress
                + 18.0 * horizontal_progress
                - 1.55 * metrics.horizontal_distance
                - 1.20 * clearance_error
                - 1.80 * high_above_target
                - 0.30 * relative_horizontal_speed
                - 0.25 * relative_vertical_speed
                - 0.12 * action_smoothness
                - 0.04 * action_energy
                - 3.00 * premature_descent
            )
            if metrics.horizontal_distance < 0.75:
                reward += 14.0 * vertical_progress
                reward -= 0.50 * abs(float(self.drone_vel[2]))
            if metrics.horizontal_distance < 0.45 and 0.0 <= rel_z <= 0.35:
                reward += 12.0
                reward -= 1.60 * abs(rel_z - 0.10)
            if metrics.horizontal_distance < 0.45 and 0.0 <= rel_z <= 0.18:
                reward += 35.0
            if metrics.close_to_platform:
                reward += (
                    90.0
                    - 18.0 * metrics.distance
                    - 4.0 * relative_horizontal_speed
                    - 6.0 * relative_vertical_speed
                )
            if metrics.success:
                reward += (
                    500.0
                    - 50.0 * metrics.distance
                    - 12.0 * relative_horizontal_speed
                    - 16.0 * relative_vertical_speed
                )
            if metrics.collision or (self.drone_pos[2] <= 0.02 and not metrics.success):
                reward -= 160.0
        elif self.reward_mode == "shaped":
            progress = self.prev_distance - metrics.distance
            horizontal_progress = self.prev_horizontal_distance - metrics.horizontal_distance
            vertical_progress = self.prev_vertical_distance - metrics.vertical_distance
            action_smoothness = float(np.linalg.norm(action - self.prev_action))
            action_energy = float(np.linalg.norm(action))
            reward = (
                18.0 * progress
                + 10.0 * horizontal_progress
                - 1.25 * metrics.horizontal_distance
                - 0.45 * metrics.vertical_distance
                - 0.20 * relative_horizontal_speed
                - 0.15 * speed_delta
                - 0.04 * action_energy
                - 0.20 * action_smoothness
            )
            if metrics.horizontal_distance < 0.60:
                reward += 8.0 * vertical_progress
                reward -= 0.75 * abs(float(self.drone_vel[2]))
            if metrics.horizontal_distance < 0.25 and metrics.vertical_distance < 0.35:
                reward += 6.0
            if metrics.close_to_platform:
                reward += (
                    90.0
                    - 20.0 * metrics.distance
                    - 3.0 * abs(float(self.drone_vel[2]))
                    - 2.0 * relative_horizontal_speed
                )
            if metrics.collision or (self.drone_pos[2] <= 0.02 and not metrics.success):
                reward -= 80.0
        elif self.reward_mode == "thesis":
            progress = self.prev_distance - metrics.distance
            horizontal_progress = self.prev_horizontal_distance - metrics.horizontal_distance
            vertical_progress = self.prev_vertical_distance - metrics.vertical_distance
            action_smoothness = float(np.linalg.norm(action - self.prev_action))
            action_energy = float(np.linalg.norm(action))
            rel_z = float(self.drone_pos[2] - self._platform_position()[2])

            target_clearance = np.clip(0.12 + 0.85 * metrics.horizontal_distance, 0.12, 1.65)
            clearance_error = abs(rel_z - target_clearance)
            premature_descent = max(0.0, 0.35 - rel_z) if metrics.horizontal_distance > 0.35 else 0.0

            reward = (
                26.0 * progress
                + 18.0 * horizontal_progress
                - 2.20 * metrics.horizontal_distance
                - 0.55 * clearance_error
                - 0.35 * relative_horizontal_speed
                - 0.10 * action_energy
                - 0.28 * action_smoothness
                - 2.00 * premature_descent
            )
            if metrics.horizontal_distance < 0.80:
                reward += 9.0 * vertical_progress
                reward -= 0.65 * abs(float(self.drone_vel[2]))
            if metrics.horizontal_distance < 0.35 and metrics.vertical_distance < 0.45:
                reward += 10.0
            if metrics.horizontal_distance < 0.22 and metrics.vertical_distance < 0.25:
                reward += 18.0
            if metrics.success:
                reward += (
                    650.0
                    - 70.0 * metrics.distance
                    - 8.0 * abs(float(self.drone_vel[2]))
                    - 6.0 * relative_horizontal_speed
                )
            if metrics.collision or (self.drone_pos[2] <= 0.02 and not metrics.success):
                reward -= 180.0
        else:
            progress = self.prev_distance - metrics.distance
            horizontal_progress = self.prev_horizontal_distance - metrics.horizontal_distance
            vertical_progress = self.prev_vertical_distance - metrics.vertical_distance
            action_smoothness = float(np.linalg.norm(action - self.prev_action))
            action_energy = float(np.linalg.norm(action))
            rel_z = float(self.drone_pos[2] - self._platform_position()[2])
            rel_z_positive = max(0.0, rel_z)
            target_clearance = np.clip(0.10 + 0.55 * metrics.horizontal_distance, 0.07, 1.00)
            clearance_error = abs(rel_z_positive - target_clearance)
            premature_touchdown = max(0.0, 0.12 - rel_z) if metrics.horizontal_distance > 0.35 else 0.0

            reward = (
                28.0 * progress
                + 22.0 * horizontal_progress
                + 10.0 * vertical_progress
                - 2.80 * metrics.horizontal_distance
                - 1.50 * clearance_error
                - 0.80 * relative_horizontal_speed
                - 0.65 * relative_vertical_speed
                - 0.10 * action_energy
                - 0.35 * action_smoothness
                - 4.00 * premature_touchdown
            )
            if metrics.horizontal_distance < 0.70:
                reward += 8.0
                reward -= 1.20 * relative_vertical_speed
            if metrics.horizontal_distance < 0.45 and 0.0 <= rel_z <= 0.35:
                reward += 18.0
                reward -= 1.40 * relative_horizontal_speed
            if metrics.close_to_platform:
                reward += (
                    45.0
                    - 12.0 * metrics.distance
                    - 8.0 * relative_vertical_speed
                    - 5.0 * relative_horizontal_speed
                )
            if metrics.success:
                reward += (
                    850.0
                    - 40.0 * metrics.distance
                    - 20.0 * relative_vertical_speed
                    - 12.0 * relative_horizontal_speed
                )
            if metrics.collision or (self.drone_pos[2] <= 0.02 and not metrics.success):
                reward -= 220.0

        self.prev_distance = metrics.distance
        self.prev_horizontal_distance = metrics.horizontal_distance
        self.prev_vertical_distance = metrics.vertical_distance
        return float(reward)

    def _paper_reward(self, metrics: PaperLandingMetrics, speed_delta: float) -> float:
        if metrics.close_to_platform:
            return float(
                self.params.reward_c1
                - self.params.reward_c2 * metrics.distance
                - abs(float(self.drone_vel[2]))
                - speed_delta
            )
        return float(-self.params.reward_c3 * metrics.distance - speed_delta)

    def _metrics(self) -> PaperLandingMetrics:
        platform_pos = self._platform_position()
        platform_vel = self._platform_velocity()
        rel = self.drone_pos - platform_pos
        rel_vel = self.drone_vel - platform_vel
        horizontal = float(np.linalg.norm(rel[:2]))
        vertical = abs(float(rel[2]))
        distance = float(np.linalg.norm(rel))
        relative_horizontal_speed = float(np.linalg.norm(rel_vel[:2]))
        relative_vertical_speed = abs(float(rel_vel[2]))
        thresholds = {
            "strict": self.strict_threshold,
            "precision": self.precision_threshold,
            "landing_zone": self.landing_zone_threshold,
            "practical": self.practical_threshold,
            "landing": self.landing_threshold,
            "settled": self.settled_threshold,
        }
        threshold = thresholds[self.success_mode]
        self.close_threshold = threshold
        close_to_platform = bool(np.all(np.abs(rel) <= threshold))
        if self.success_mode in {"landing", "settled"}:
            above_platform = 0.0 <= float(rel[2]) <= threshold[2]
            max_horizontal_speed = 0.80 if self.success_mode == "landing" else 0.35
            max_vertical_speed = 0.80 if self.success_mode == "landing" else 0.25
            success = bool(
                abs(float(rel[0])) <= threshold[0]
                and abs(float(rel[1])) <= threshold[1]
                and above_platform
                and relative_horizontal_speed <= max_horizontal_speed
                and relative_vertical_speed <= max_vertical_speed
            )
        else:
            success = close_to_platform
        board_x, board_y, _ = self.params.landing_board_size
        on_board_xy = abs(float(rel[0])) <= board_x / 2.0 and abs(float(rel[1])) <= board_y / 2.0
        collision = bool(on_board_xy and self.drone_pos[2] <= 0.02 and not success)
        return PaperLandingMetrics(
            distance,
            horizontal,
            vertical,
            relative_horizontal_speed,
            relative_vertical_speed,
            success,
            collision,
            close_to_platform,
        )

    def _info(self, metrics: PaperLandingMetrics | None = None) -> dict[str, Any]:
        metrics = metrics or self._metrics()
        return {
            "task_name": self.task.name,
            "task_split": self.task.split,
            "distance": metrics.distance,
            "horizontal_distance": metrics.horizontal_distance,
            "vertical_distance": metrics.vertical_distance,
            "relative_horizontal_speed": metrics.relative_horizontal_speed,
            "relative_vertical_speed": metrics.relative_vertical_speed,
            "success": metrics.success,
            "collision": metrics.collision,
            "close_to_platform": metrics.close_to_platform,
            "physical_action": self._physical_action(self.prev_action),
            "observation_mode": self.observation_mode,
            "control_mode": self.control_mode,
            "residual_scale": self.residual_scale,
            "reward_mode": self.reward_mode,
            "curriculum_level": self.curriculum_level,
            "success_mode": self.success_mode,
            "success_threshold_x": float(self.close_threshold[0]),
            "success_threshold_y": float(self.close_threshold[1]),
            "success_threshold_z": float(self.close_threshold[2]),
            "start_mode": self.start_mode,
            "start_offset_x": float(self.start_offset[0]),
            "start_offset_y": float(self.start_offset[1]),
            "start_offset_z": float(self.start_offset[2]),
            "task_speed_scale": self.task_speed_scale,
            "attitude_scale": self.attitude_scale,
        }

    def _physical_action(self, action: np.ndarray) -> tuple[float, float, float, float]:
        return (
            float(action[0] * self.max_pitch),
            float(action[1] * self.max_roll),
            float(action[2] * self.max_yaw_rate),
            float(scale_unit_to_range(action[3], self.thrust_min, self.thrust_max)),
        )

    def _sync_mujoco(self) -> None:
        qpos = self.data.qpos.copy()
        qvel = self.data.qvel.copy()
        platform_pos = self._platform_position()
        platform_vel = self._platform_velocity()

        qpos[:3] = self.drone_pos - np.array([-1.5, 0.0, 2.0])
        qpos[3:6] = self.euler
        qpos[10:13] = platform_pos - np.array([-0.03, 0.0, 0.1])
        qvel[:3] = self.drone_vel
        qvel[3:6] = 0.0
        qvel[10:13] = platform_vel

        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        mujoco.mj_forward(self.model, self.data)

    def _task_time(self) -> float:
        return self.step_count * self.frame_dt * self.task_speed_scale

    def _platform_position(self) -> np.ndarray:
        return np.array(self.task.position(self._task_time()), dtype=np.float64)

    def _platform_velocity(self) -> np.ndarray:
        return np.array(self.task.velocity(self._task_time()), dtype=np.float64) * self.task_speed_scale

    @staticmethod
    def _parse_start_offset(value: tuple[float, float, float] | list[float] | str | None) -> np.ndarray:
        if value is None or value == "":
            return np.array([0.0, 0.0, 0.65], dtype=np.float64)
        if isinstance(value, str):
            parts = [float(item.strip()) for item in value.split(",") if item.strip()]
        else:
            parts = [float(item) for item in value]
        if len(parts) != 3:
            raise ValueError("start_offset must have three values: x,y,z")
        return np.array(parts, dtype=np.float64)
