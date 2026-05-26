#!/usr/bin/env python3
"""Train a standard RL baseline on the landing task distribution."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import DDPG, PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv

from meta_landing.envs import DroneLandingEnv, PaperLandingEnv
from meta_landing.paper_config import PAPER_PARAMS
from meta_landing.trajectories import tasks_by_split


ALGORITHMS = {
    "ppo": PPO,
    "sac": SAC,
    "td3": TD3,
    "ddpg": DDPG,
}

PAPER_HORIZONTAL_SUCCESS_THRESHOLD = float(np.linalg.norm(PAPER_PARAMS.close_threshold[:2]))


class EpisodeCsvCallback(BaseCallback):
    """Write per-episode training metrics for final comparison plots."""

    def __init__(self, log_path: Path):
        super().__init__()
        self.log_path = log_path
        self.file = None
        self.writer = None
        self.episode_count = 0

    def _on_training_start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.log_path.open("w", newline="")
        fieldnames = [
            "step",
            "episode",
            "episode_steps",
            "episode_return",
            "success",
            "collision",
            "distance",
            "horizontal_distance",
            "vertical_distance",
            "task_name",
            "task_split",
        ]
        self.writer = csv.DictWriter(self.file, fieldnames=fieldnames)
        self.writer.writeheader()

    def _on_step(self) -> bool:
        if self.writer is None:
            return True
        for info in self.locals.get("infos", []):
            episode_info = info.get("episode")
            if episode_info is None:
                continue
            self.episode_count += 1
            self.writer.writerow(
                {
                    "step": self.num_timesteps,
                    "episode": self.episode_count,
                    "episode_steps": int(episode_info["l"]),
                    "episode_return": float(episode_info["r"]),
                    "success": int(bool(info.get("success", False))),
                    "collision": int(bool(info.get("collision", False))),
                    "distance": float(info.get("distance", float("nan"))),
                    "horizontal_distance": float(info.get("horizontal_distance", float("nan"))),
                    "vertical_distance": float(info.get("vertical_distance", float("nan"))),
                    "task_name": info.get("task_name", ""),
                    "task_split": info.get("task_split", ""),
                }
            )
            self.file.flush()
        return True

    def _on_training_end(self) -> None:
        if self.file is not None:
            self.file.close()
            self.file = None
            self.writer = None


class CurriculumCallback(BaseCallback):
    """Progressively expand the training task family for pure-RL experiments."""

    def __init__(self, enabled: bool, total_timesteps: int):
        super().__init__()
        self.enabled = enabled
        self.total_timesteps = max(total_timesteps, 1)
        self.last_level = ""

    def _on_step(self) -> bool:
        if not self.enabled:
            return True
        progress = self.num_timesteps / self.total_timesteps
        if progress < 0.25:
            level = "line"
        elif progress < 0.50:
            level = "line_sine"
        elif progress < 0.75:
            level = "line_sine_arc"
        else:
            level = "all"
        if level != self.last_level:
            self.training_env.env_method("set_curriculum_level", level)
            self.last_level = level
        return True


class ValidationCheckpointCallback(BaseCallback):
    """Evaluate fixed tasks during training and keep the best checkpoint."""

    def __init__(
        self,
        enabled: bool,
        eval_freq: int,
        log_path: Path,
        best_model_path: Path,
        env_name: str,
        observation_mode: str,
        control_mode: str,
        residual_scale: float,
        reward_mode: str,
        split: str,
        task_families: str,
        task_names: str,
        episodes: int,
        randomize_start: bool,
        success_mode: str,
        eval_success_mode: str,
        start_mode: str,
        start_offset: str,
        task_speed_scale: float,
        attitude_scale: float,
        checkpoint_metric: str,
    ):
        super().__init__()
        self.enabled = enabled and eval_freq > 0
        self.eval_freq = max(eval_freq, 1)
        self.log_path = log_path
        self.best_model_path = best_model_path
        self.env_name = env_name
        self.observation_mode = observation_mode
        self.control_mode = control_mode
        self.residual_scale = residual_scale
        self.reward_mode = reward_mode
        self.split = split
        self.task_families = task_families
        self.task_names = task_names
        self.episodes = max(episodes, 1)
        self.randomize_start = randomize_start
        self.success_mode = success_mode
        self.eval_success_mode = eval_success_mode or success_mode
        self.start_mode = start_mode
        self.start_offset = start_offset
        self.task_speed_scale = task_speed_scale
        self.attitude_scale = attitude_scale
        self.checkpoint_metric = checkpoint_metric
        self.next_eval = self.eval_freq
        self.best_success = -1.0
        self.best_distance = float("inf")
        self.file = None
        self.writer = None

    def _on_training_start(self) -> None:
        if not self.enabled:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.log_path.open("w", newline="")
        fieldnames = [
            "step",
            "split",
            "tasks",
            "episodes",
            "success_rate",
            "paper_horizontal_success_rate",
            "mean_return",
            "mean_distance",
            "mean_horizontal_distance",
            "mean_vertical_distance",
            "mean_steps",
            "score",
            "saved_best",
        ]
        self.writer = csv.DictWriter(self.file, fieldnames=fieldnames)
        self.writer.writeheader()

    def _selected_tasks(self):
        tasks = tasks_by_split(self.split)  # type: ignore[arg-type]
        if self.task_families:
            families = {item.strip() for item in self.task_families.split(",") if item.strip()}
            tasks = [task for task in tasks if task.family in families]
        if self.task_names:
            names = {item.strip() for item in self.task_names.split(",") if item.strip()}
            tasks = [task for task in tasks if task.name in names]
        if not tasks:
            raise RuntimeError("No validation tasks selected")
        return tasks

    def _evaluate(self) -> dict[str, float | int | str]:
        rows = []
        tasks = self._selected_tasks()
        for task in tasks:
            for episode in range(self.episodes):
                if self.env_name == "paper":
                    env = PaperLandingEnv(
                        task_name=task.name,
                        observation_mode=self.observation_mode,
                        control_mode=self.control_mode,
                        residual_scale=self.residual_scale,
                        reward_mode=self.reward_mode,
                        success_mode=self.eval_success_mode,
                        start_mode=self.start_mode,
                        start_offset=self.start_offset,
                        task_speed_scale=self.task_speed_scale,
                        attitude_scale=self.attitude_scale,
                    )
                else:
                    env = DroneLandingEnv(task_name=task.name)
                obs, info = env.reset(seed=10_000 + episode, options={"randomize_start": self.randomize_start})
                episode_return = 0.0
                for step in range(env.max_episode_steps):
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    episode_return += float(reward)
                    if terminated or truncated:
                        break
                rows.append(
                    {
                        "success": int(bool(info["success"])),
                        "paper_horizontal_success": int(
                            float(info["horizontal_distance"]) <= PAPER_HORIZONTAL_SUCCESS_THRESHOLD
                        ),
                        "episode_return": episode_return,
                        "distance": float(info["distance"]),
                        "horizontal_distance": float(info["horizontal_distance"]),
                        "vertical_distance": float(info["vertical_distance"]),
                        "steps": step + 1,
                    }
                )
                env.close()
        success_rate = float(np.mean([row["success"] for row in rows]))
        mean_distance = float(np.mean([row["distance"] for row in rows]))
        paper_horizontal_success_rate = float(np.mean([row["paper_horizontal_success"] for row in rows]))
        score = paper_horizontal_success_rate * 100.0 - mean_distance
        return {
            "step": self.num_timesteps,
            "split": self.split,
            "tasks": ",".join(task.name for task in tasks),
            "episodes": len(rows),
            "success_rate": success_rate,
            "paper_horizontal_success_rate": paper_horizontal_success_rate,
            "mean_return": float(np.mean([row["episode_return"] for row in rows])),
            "mean_distance": mean_distance,
            "mean_horizontal_distance": float(np.mean([row["horizontal_distance"] for row in rows])),
            "mean_vertical_distance": float(np.mean([row["vertical_distance"] for row in rows])),
            "mean_steps": float(np.mean([row["steps"] for row in rows])),
            "score": score,
        }

    def _on_step(self) -> bool:
        if not self.enabled or self.num_timesteps < self.next_eval:
            return True
        while self.next_eval <= self.num_timesteps:
            self.next_eval += self.eval_freq
        result = self._evaluate()
        if self.checkpoint_metric == "success":
            success_rate = float(result["success_rate"])
        else:
            success_rate = float(result.get("paper_horizontal_success_rate", result["success_rate"]))
        mean_distance = float(result["mean_distance"])
        saved_best = success_rate > self.best_success or (
            success_rate == self.best_success and mean_distance < self.best_distance
        )
        if saved_best:
            self.best_success = success_rate
            self.best_distance = mean_distance
            self.best_model_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(self.best_model_path)
        if self.writer is not None:
            self.writer.writerow({**result, "saved_best": int(saved_best)})
            self.file.flush()
        return True

    def _on_training_end(self) -> None:
        if self.file is not None:
            self.file.close()
            self.file = None
            self.writer = None


class MultiCallback(BaseCallback):
    def __init__(self, callbacks: list[BaseCallback]):
        super().__init__()
        self.callbacks = callbacks

    def _init_callback(self) -> None:
        for callback in self.callbacks:
            callback.init_callback(self.model)

    def _on_training_start(self) -> None:
        for callback in self.callbacks:
            callback.on_training_start(self.locals, self.globals)

    def _on_step(self) -> bool:
        return all(callback.on_step() for callback in self.callbacks)

    def _on_training_end(self) -> None:
        for callback in self.callbacks:
            callback.on_training_end()


def make_env(
    env_name: str,
    observation_mode: str,
    control_mode: str,
    residual_scale: float,
    reward_mode: str,
    curriculum_level: str,
    train_task_names: str,
    randomize_start: bool,
    success_mode: str,
    start_mode: str,
    start_offset: str,
    task_speed_scale: float,
    attitude_scale: float,
):
    if env_name == "paper":
        env = PaperLandingEnv(
            task_split="train",
            sample_task_on_reset=True,
            observation_mode=observation_mode,
            control_mode=control_mode,
            residual_scale=residual_scale,
            reward_mode=reward_mode,
            curriculum_level=curriculum_level,
            task_names=[item.strip() for item in train_task_names.split(",") if item.strip()],
            randomize_start_on_reset=randomize_start,
            success_mode=success_mode,
            start_mode=start_mode,
            start_offset=start_offset,
            task_speed_scale=task_speed_scale,
            attitude_scale=attitude_scale,
        )
    else:
        env = DroneLandingEnv(task_split="train", sample_task_on_reset=True)
    return Monitor(env)


def collect_heuristic_pairs(
    samples: int,
    seed: int,
    env_name: str,
    observation_mode: str,
    control_mode: str,
    residual_scale: float,
    reward_mode: str,
    success_mode: str,
    start_mode: str,
    start_offset: str,
    task_speed_scale: float,
    attitude_scale: float,
    train_task_names: str,
    randomize_start: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if samples <= 0 or env_name != "paper":
        return np.empty((0,)), np.empty((0,))
    rng = np.random.default_rng(seed)
    task_names = [item.strip() for item in train_task_names.split(",") if item.strip()]
    tasks = task_names or [task.name for task in tasks_by_split("train")]
    env = PaperLandingEnv(
        task_name=tasks[0],
        observation_mode=observation_mode,
        control_mode=control_mode,
        residual_scale=residual_scale,
        reward_mode=reward_mode,
        success_mode=success_mode,
        start_mode=start_mode,
        start_offset=start_offset,
        task_speed_scale=task_speed_scale,
        attitude_scale=attitude_scale,
    )
    obs_rows: list[np.ndarray] = []
    action_rows: list[np.ndarray] = []
    try:
        while len(obs_rows) < samples:
            task_name = tasks[int(rng.integers(0, len(tasks)))]
            obs, _ = env.reset(
                seed=int(rng.integers(0, 1_000_000)),
                options={"task_name": task_name, "randomize_start": randomize_start},
            )
            for _ in range(env.max_episode_steps):
                action = env.heuristic_action(obs)
                next_obs, _, terminated, truncated, _ = env.step(action)
                obs_rows.append(obs.copy())
                action_rows.append(action.copy())
                obs = next_obs
                if len(obs_rows) >= samples or terminated or truncated:
                    break
    finally:
        env.close()
    return np.asarray(obs_rows, dtype=np.float32), np.asarray(action_rows, dtype=np.float32)


def deterministic_policy_action(model, algo: str, obs_tensor: torch.Tensor) -> torch.Tensor:
    if algo == "ppo":
        return model.policy.get_distribution(obs_tensor).distribution.mean
    return model.policy.actor(obs_tensor)


def warm_start_policy(model, algo: str, obs_np: np.ndarray, action_np: np.ndarray, steps: int) -> None:
    if steps <= 0 or len(obs_np) == 0:
        return
    device = model.device
    obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
    target = torch.as_tensor(action_np, dtype=torch.float32, device=device)
    if algo == "ppo":
        optimizer = model.policy.optimizer
    else:
        optimizer = torch.optim.Adam(model.policy.actor.parameters(), lr=3e-4)
    batch_size = min(256, obs.shape[0])
    for step in range(steps):
        indices = torch.randint(0, obs.shape[0], (batch_size,), device=device)
        pred = deterministic_policy_action(model, algo, obs[indices])
        loss = F.mse_loss(pred, target[indices])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % 500 == 0:
            print(f"bc_step={step + 1} bc_loss={float(loss.detach().cpu()):.6f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=ALGORITHMS, default="ppo")
    parser.add_argument("--timesteps", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--init-model", default="", help="Optional existing SB3 model to continue from.")
    parser.add_argument("--out-dir", default="models/baselines")
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument("--env", choices=["velocity", "paper"], default="velocity")
    parser.add_argument("--observation-mode", choices=["paper", "extended"], default="paper")
    parser.add_argument("--control-mode", choices=["raw", "residual", "velocity", "cascade"], default="raw")
    parser.add_argument("--residual-scale", type=float, default=0.15)
    parser.add_argument("--reward-mode", choices=["paper", "paper_shaped", "shaped", "thesis", "touchdown"], default="paper")
    parser.add_argument(
        "--success-mode",
        choices=["strict", "precision", "landing_zone", "practical", "landing", "settled"],
        default="strict",
    )
    parser.add_argument(
        "--eval-success-mode",
        choices=["", "strict", "precision", "landing_zone", "practical", "landing", "settled"],
        default="",
        help="Optional success mode for checkpoint validation; defaults to --success-mode.",
    )
    parser.add_argument("--start-mode", choices=["fixed", "near_platform"], default="fixed")
    parser.add_argument("--start-offset", default="", help="Relative start offset x,y,z when --start-mode near_platform.")
    parser.add_argument("--task-speed-scale", type=float, default=1.0)
    parser.add_argument("--attitude-scale", type=float, default=1.0)
    parser.add_argument("--curriculum-level", choices=["line", "line_sine", "line_sine_arc", "all"], default="all")
    parser.add_argument("--train-task-names", default="", help="Comma-separated train task names sampled during training.")
    parser.add_argument("--progressive-curriculum", action="store_true")
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument("--randomize-start", action="store_true")
    parser.add_argument("--manifest", default="", help="Optional JSON file describing the training run.")
    parser.add_argument("--train-log", default="", help="Optional CSV file for per-episode training metrics.")
    parser.add_argument("--eval-freq", type=int, default=0, help="Save best checkpoint every N timesteps when > 0.")
    parser.add_argument("--eval-log", default="", help="Optional CSV for validation checkpoints.")
    parser.add_argument("--best-model", default="", help="Optional path for best validation model.")
    parser.add_argument("--eval-split", choices=["train", "test"], default="test")
    parser.add_argument("--eval-task-families", default="")
    parser.add_argument("--eval-task-names", default="")
    parser.add_argument("--eval-episodes", type=int, default=2)
    parser.add_argument("--eval-randomize-start", action="store_true")
    parser.add_argument(
        "--checkpoint-metric",
        choices=["paper_horizontal", "success"],
        default="paper_horizontal",
        help="Metric used to keep the best validation checkpoint.",
    )
    parser.add_argument("--train-freq", type=int, default=8, help="Off-policy update interval in environment steps.")
    parser.add_argument("--gradient-steps", type=int, default=1, help="Gradient updates per off-policy train event.")
    parser.add_argument("--learning-starts", type=int, default=1_000, help="Off-policy warmup steps before learning.")
    parser.add_argument("--action-noise", type=float, default=0.10, help="Gaussian action noise sigma for TD3/DDPG.")
    parser.add_argument("--learning-rate", type=float, default=PAPER_PARAMS.learning_rates[0])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--ppo-batch-size", type=int, default=128)
    parser.add_argument("--ppo-n-steps", type=int, default=512)
    parser.add_argument("--ppo-ent-coef", type=float, default=0.0)
    parser.add_argument("--sac-ent-coef", default="auto")
    parser.add_argument("--bc-steps", type=int, default=0, help="Supervised warm-start steps from env.heuristic_action.")
    parser.add_argument("--bc-samples", type=int, default=4096, help="Number of heuristic state-action pairs for warm-start.")
    args = parser.parse_args()

    started = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    initial_curriculum = "line" if args.progressive_curriculum else args.curriculum_level
    env = DummyVecEnv(
        [
            lambda: make_env(
                args.env,
                args.observation_mode,
                args.control_mode,
                args.residual_scale,
                args.reward_mode,
                initial_curriculum,
                args.train_task_names,
                args.randomize_start,
                args.success_mode,
                args.start_mode,
                args.start_offset,
                args.task_speed_scale,
                args.attitude_scale,
            )
            for _ in range(max(args.n_envs, 1))
        ]
    )
    model_cls = ALGORITHMS[args.algo]
    common_kwargs = dict(
        env=env,
        verbose=args.verbose,
        seed=args.seed,
        device=args.device,
        tensorboard_log="runs/baselines",
    )
    if args.init_model:
        model = model_cls.load(args.init_model, env=env, device=args.device)
        model.set_random_seed(args.seed)
    elif args.algo == "ppo":
        model = model_cls(
            "MlpPolicy",
            n_steps=args.ppo_n_steps,
            batch_size=args.ppo_batch_size,
            learning_rate=args.learning_rate,
            ent_coef=args.ppo_ent_coef,
            **common_kwargs,
        )
    else:
        action_dim = int(env.action_space.shape[0])
        off_policy_kwargs = {}
        if args.algo in {"td3", "ddpg"}:
            off_policy_kwargs["action_noise"] = NormalActionNoise(
                mean=np.zeros(action_dim),
                sigma=args.action_noise * np.ones(action_dim),
            )
        if args.algo == "sac":
            off_policy_kwargs["ent_coef"] = args.sac_ent_coef
        model = model_cls(
            "MlpPolicy",
            learning_rate=args.learning_rate,
            buffer_size=100_000,
            batch_size=args.batch_size,
            learning_starts=args.learning_starts,
            train_freq=(args.train_freq, "step"),
            gradient_steps=args.gradient_steps,
            **off_policy_kwargs,
            **common_kwargs,
        )

    if args.bc_steps > 0:
        obs_np, action_np = collect_heuristic_pairs(
            args.bc_samples,
            args.seed + 77,
            args.env,
            args.observation_mode,
            args.control_mode,
            args.residual_scale,
            args.reward_mode,
            args.success_mode,
            args.start_mode,
            args.start_offset,
            args.task_speed_scale,
            args.attitude_scale,
            args.train_task_names,
            args.randomize_start,
        )
        warm_start_policy(model, args.algo, obs_np, action_np, args.bc_steps)

    save_path = out_dir / f"{args.algo}_{args.env}_landing_{args.timesteps}_steps"
    train_log_path = Path(args.train_log) if args.train_log else save_path.with_name(f"{save_path.name}_train.csv")
    eval_log_path = Path(args.eval_log) if args.eval_log else save_path.with_name(f"{save_path.name}_eval_checkpoints.csv")
    best_model_path = Path(args.best_model) if args.best_model else save_path.with_name(f"{save_path.name}_best")
    callback = MultiCallback(
        [
            EpisodeCsvCallback(train_log_path),
            CurriculumCallback(args.progressive_curriculum, args.timesteps),
            ValidationCheckpointCallback(
                args.eval_freq > 0,
                args.eval_freq,
                eval_log_path,
                best_model_path,
                args.env,
                args.observation_mode,
                args.control_mode,
                args.residual_scale,
                args.reward_mode,
                args.eval_split,
                args.eval_task_families,
                args.eval_task_names,
                args.eval_episodes,
                args.eval_randomize_start,
                args.success_mode,
                args.eval_success_mode,
                args.start_mode,
                args.start_offset,
                args.task_speed_scale,
                args.attitude_scale,
                args.checkpoint_metric,
            ),
        ]
    )
    model.learn(total_timesteps=args.timesteps, progress_bar=False, callback=callback)
    model.save(save_path)
    manifest_path = Path(args.manifest) if args.manifest else save_path.with_suffix(".manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "algorithm": {"name": args.algo, "library": "stable-baselines3"},
                "command_args": vars(args),
                "environment": {
                    "name": args.env,
                    "observation_mode": args.observation_mode,
                    "control_mode": args.control_mode,
                    "residual_scale": args.residual_scale,
                    "reward_mode": args.reward_mode,
                    "success_mode": args.success_mode,
                    "start_mode": args.start_mode,
                    "start_offset": args.start_offset,
                    "task_speed_scale": args.task_speed_scale,
                    "attitude_scale": args.attitude_scale,
                    "curriculum_level": initial_curriculum,
                    "progressive_curriculum": args.progressive_curriculum,
                    "train_task_names": args.train_task_names,
                    "n_envs": args.n_envs,
                    "randomize_start": args.randomize_start,
                    "eval_randomize_start": args.eval_randomize_start,
                    "learning_rate": args.learning_rate,
                    "checkpoint_metric": args.checkpoint_metric,
                    "bc_steps": args.bc_steps,
                    "bc_samples": args.bc_samples,
                    "frame_rate_hz": PAPER_PARAMS.training_frequency_hz,
                },
                "artifacts": {
                    "model": f"{save_path}.zip",
                    "best_model": f"{best_model_path}.zip" if args.eval_freq > 0 else "",
                    "manifest": str(manifest_path),
                    "train_log": str(train_log_path),
                    "eval_log": str(eval_log_path) if args.eval_freq > 0 else "",
                },
                "elapsed_seconds": time.time() - started,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    env.close()
    print(f"saved={save_path}.zip")
    print(f"train_log={train_log_path}")
    print(f"manifest={manifest_path}")


if __name__ == "__main__":
    main()
