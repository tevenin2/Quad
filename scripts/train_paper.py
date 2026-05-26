#!/usr/bin/env python3
"""Train directly implemented SAC/Meta-SAC agents on the paper-style env."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import torch.nn.functional as F

from meta_landing.algorithms import AdapterOnlySACAgent, MetaSACAgent, MetaSACConfig, SACAgent, SACConfig
from meta_landing.algorithms.replay_buffer import ReplayBuffer
from meta_landing.envs import PaperLandingEnv
from meta_landing.paper_config import PAPER_PARAMS
from meta_landing.trajectories import summarize_tasks, tasks_by_split

PAPER_HORIZONTAL_SUCCESS_THRESHOLD = float(np.linalg.norm(PAPER_PARAMS.close_threshold[:2]))


def task_id_map() -> dict[str, int]:
    return {task.name: index for index, task in enumerate(tasks_by_split("train"))}


def parse_task_names(task_names: str) -> list[str]:
    return [item.strip() for item in task_names.split(",") if item.strip()]


def selected_tasks(split: str, task_names: str):
    tasks = tasks_by_split(split)  # type: ignore[arg-type]
    names = set(parse_task_names(task_names))
    if names:
        tasks = [task for task in tasks if task.name in names]
    if not tasks:
        raise RuntimeError(f"No tasks selected for split={split!r}, task_names={task_names!r}")
    return tasks


def collect_heuristic_dataset(
    samples: int,
    seed: int,
    observation_mode: str = "paper",
    control_mode: str = "raw",
    reward_mode: str = "paper",
    success_mode: str = "strict",
    start_mode: str = "fixed",
    start_offset: str = "",
    task_speed_scale: float = 1.0,
    task_names: str = "",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    obs_list: list[np.ndarray] = []
    action_list: list[np.ndarray] = []
    transition_list: list[np.ndarray] = []
    tasks = selected_tasks("train", task_names) if task_names else tasks_by_split("train")
    env = PaperLandingEnv(
        task_name=tasks[0].name,
        observation_mode=observation_mode,
        control_mode=control_mode,
        reward_mode=reward_mode,
        success_mode=success_mode,
        start_mode=start_mode,
        start_offset=start_offset,
        task_speed_scale=task_speed_scale,
    )
    try:
        while len(obs_list) < samples:
            task = tasks[int(rng.integers(0, len(tasks)))]
            obs, _ = env.reset(seed=int(rng.integers(0, 1_000_000)), options={"task_name": task.name, "randomize_start": True})
            for _ in range(env.max_episode_steps):
                action = env.heuristic_action(obs)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                obs_list.append(obs.copy())
                action_list.append(action.copy())
                transition_list.append(
                    np.concatenate([obs, action, np.array([reward], dtype=np.float32), next_obs]).astype(np.float32)
                )
                obs = next_obs
                if len(obs_list) >= samples or terminated or truncated:
                    break
    finally:
        env.close()
    return (
        np.asarray(obs_list, dtype=np.float32),
        np.asarray(action_list, dtype=np.float32),
        np.asarray(transition_list, dtype=np.float32),
    )


def collect_heuristic_pairs(
    samples: int,
    seed: int,
    observation_mode: str = "paper",
    control_mode: str = "raw",
    reward_mode: str = "paper",
    success_mode: str = "strict",
    start_mode: str = "fixed",
    start_offset: str = "",
    task_speed_scale: float = 1.0,
    task_names: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    obs, actions, _ = collect_heuristic_dataset(
        samples,
        seed,
        observation_mode,
        control_mode,
        reward_mode,
        success_mode,
        start_mode,
        start_offset,
        task_speed_scale,
        task_names,
    )
    return obs, actions


def seed_replay_with_heuristic(
    replay: ReplayBuffer,
    samples: int,
    seed: int,
    observation_mode: str,
    control_mode: str,
    reward_mode: str,
    success_mode: str,
    start_mode: str,
    start_offset: str,
    task_speed_scale: float,
    task_names: str,
    reward_scale: float,
    task_ids: dict[str, int],
) -> int:
    if samples <= 0:
        return 0
    rng = np.random.default_rng(seed)
    tasks = selected_tasks("train", task_names) if task_names else tasks_by_split("train")
    env = PaperLandingEnv(
        task_name=tasks[0].name,
        observation_mode=observation_mode,
        control_mode=control_mode,
        reward_mode=reward_mode,
        success_mode=success_mode,
        start_mode=start_mode,
        start_offset=start_offset,
        task_speed_scale=task_speed_scale,
    )
    added = 0
    try:
        while added < samples:
            task = tasks[int(rng.integers(0, len(tasks)))]
            obs, info = env.reset(
                seed=int(rng.integers(0, 1_000_000)),
                options={"task_name": task.name, "randomize_start": True},
            )
            for _ in range(env.max_episode_steps):
                action = env.heuristic_action(obs)
                next_obs, reward, terminated, truncated, next_info = env.step(action)
                done = terminated or truncated
                replay.add(obs, action, reward * reward_scale, next_obs, done, task_ids.get(info["task_name"], 0))
                added += 1
                obs = next_obs
                info = next_info
                if added >= samples or done:
                    break
    finally:
        env.close()
    return added


def evaluate_agent(
    agent,
    algo: str,
    step: int,
    split: str,
    task_names: str,
    episodes: int,
    seed: int,
    observation_mode: str,
    control_mode: str,
    reward_mode: str,
    success_mode: str,
    eval_success_mode: str,
    start_mode: str,
    start_offset: str,
    task_speed_scale: float,
) -> dict[str, float | int | str]:
    rows: list[dict[str, float | int | str]] = []
    tasks = selected_tasks(split, task_names)
    eval_success_mode = eval_success_mode or success_mode
    for task in tasks:
        for episode in range(episodes):
            env = PaperLandingEnv(
                task_name=task.name,
                observation_mode=observation_mode,
                control_mode=control_mode,
                reward_mode=reward_mode,
                success_mode=eval_success_mode,
                start_mode=start_mode,
                start_offset=start_offset,
                task_speed_scale=task_speed_scale,
            )
            obs, info = env.reset(seed=seed + episode)
            if hasattr(agent, "reset_context"):
                agent.reset_context()
            total_reward = 0.0
            final_info = info
            for env_step in range(env.max_episode_steps):
                action = env.heuristic_action(obs) if algo == "heuristic" else agent.act(obs, deterministic=True)
                next_obs, reward, terminated, truncated, final_info = env.step(action)
                if hasattr(agent, "observe_transition"):
                    agent.observe_transition(obs, action, reward, next_obs)
                obs = next_obs
                total_reward += float(reward)
                if terminated or truncated:
                    break
            rows.append(
                {
                    "success": int(bool(final_info["success"])),
                    "paper_horizontal_success": int(
                        float(final_info["horizontal_distance"]) <= PAPER_HORIZONTAL_SUCCESS_THRESHOLD
                    ),
                    "distance": float(final_info["distance"]),
                    "horizontal_distance": float(final_info["horizontal_distance"]),
                    "vertical_distance": float(final_info["vertical_distance"]),
                    "steps": env_step + 1,
                    "return": total_reward,
                }
            )
            env.close()

    success_rate = float(np.mean([row["success"] for row in rows]))
    paper_horizontal_success_rate = float(np.mean([row["paper_horizontal_success"] for row in rows]))
    mean_distance = float(np.mean([row["distance"] for row in rows]))
    mean_return = float(np.mean([row["return"] for row in rows]))
    return {
        "step": step,
        "split": split,
        "tasks": ",".join(task.name for task in tasks),
        "episodes": len(rows),
        "success_rate": success_rate,
        "paper_horizontal_success_rate": paper_horizontal_success_rate,
        "mean_return": mean_return,
        "mean_distance": mean_distance,
        "mean_horizontal_distance": float(np.mean([row["horizontal_distance"] for row in rows])),
        "mean_vertical_distance": float(np.mean([row["vertical_distance"] for row in rows])),
        "mean_steps": float(np.mean([row["steps"] for row in rows])),
        # Checkpoint selection should prioritize actual landing metrics.
        # Return is useful for plots, but it can prefer hovering/early-ending
        # policies that have lower penalty while being farther from the pad.
        "score": success_rate * 1000.0 + paper_horizontal_success_rate * 100.0 - 10.0 * mean_distance + mean_return / 10000.0,
    }


def sample_contexts(transitions: torch.Tensor, batch_size: int, context_size: int, device: torch.device) -> torch.Tensor:
    indices = torch.randint(0, transitions.shape[0], (batch_size, context_size), device=device)
    return transitions[indices]


def pretrain_actor(
    agent,
    obs_dim: int,
    action_dim: int,
    transition_dim: int,
    steps: int,
    seed: int,
    observation_mode: str = "paper",
    control_mode: str = "raw",
    reward_mode: str = "paper",
    success_mode: str = "strict",
    start_mode: str = "fixed",
    start_offset: str = "",
    task_speed_scale: float = 1.0,
    task_names: str = "",
) -> None:
    if steps <= 0:
        return
    obs_np, actions_np, transitions_np = collect_heuristic_dataset(
        max(steps * 4, 512),
        seed,
        observation_mode,
        control_mode,
        reward_mode,
        success_mode,
        start_mode,
        start_offset,
        task_speed_scale,
        task_names,
    )
    obs = torch.as_tensor(obs_np, dtype=torch.float32, device=agent.device)
    target = torch.as_tensor(actions_np, dtype=torch.float32, device=agent.device)
    transitions = torch.as_tensor(transitions_np, dtype=torch.float32, device=agent.device)
    batch_size = min(256, len(obs_np))
    optimizer = agent.actor_opt
    zero_context = torch.zeros((batch_size, getattr(agent.config, "context_size", 16), transition_dim), dtype=torch.float32, device=agent.device)
    for step in range(steps):
        indices = torch.randint(0, len(obs_np), (batch_size,), device=agent.device)
        batch_obs = obs[indices]
        batch_target = target[indices]
        if hasattr(agent, "encoder"):
            if step % 2 == 0:
                context = zero_context
            else:
                context = sample_contexts(transitions, batch_size, agent.config.context_size, agent.device)
            mean, log_std = agent.encoder(context)
            encoder_loss = mean.pow(2).mean() + 0.01 * log_std.pow(2).mean()
            agent.encoder_opt.zero_grad()
            encoder_loss.backward()
            agent.encoder_opt.step()

            z = torch.zeros((batch_size, agent.config.latent_dim), dtype=torch.float32, device=agent.device)
            obs_z = torch.cat([batch_obs, z], dim=-1)
            if agent.config.use_adapter:
                pred = agent.actor.deterministic(obs_z, context)
            else:
                pred = agent.actor.deterministic(obs_z)
        elif getattr(agent, "config", None) is not None and getattr(agent.config, "use_adapter", False):
            if step % 2 == 0:
                context = zero_context
            else:
                context = sample_contexts(transitions, batch_size, agent.config.context_size, agent.device)
            pred = agent.actor.deterministic(batch_obs, context)
        else:
            pred = agent.actor.deterministic(batch_obs)
        loss = F.mse_loss(pred, batch_target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % 500 == 0:
            print(f"bc_step={step + 1} bc_loss={float(loss.detach().cpu()):.6f}")


def actor_prediction(agent, batch_obs: torch.Tensor, transition_dim: int) -> torch.Tensor:
    batch_size = batch_obs.shape[0]
    if hasattr(agent, "encoder"):
        z = torch.zeros((batch_size, agent.config.latent_dim), dtype=torch.float32, device=agent.device)
        obs_z = torch.cat([batch_obs, z], dim=-1)
        if agent.config.use_adapter:
            context = torch.zeros((batch_size, agent.config.context_size, transition_dim), dtype=torch.float32, device=agent.device)
            return agent.actor.deterministic(obs_z, context)
        return agent.actor.deterministic(obs_z)
    if getattr(agent, "config", None) is not None and getattr(agent.config, "use_adapter", False):
        context = torch.zeros((batch_size, agent.config.context_size, transition_dim), dtype=torch.float32, device=agent.device)
        return agent.actor.deterministic(batch_obs, context)
    return agent.actor.deterministic(batch_obs)


def set_optimizer_lr(optimizer: torch.optim.Optimizer | None, lr: float | None) -> None:
    if optimizer is None or lr is None or lr < 0:
        return
    for group in optimizer.param_groups:
        group["lr"] = lr


def bc_regularization_step(agent, obs: torch.Tensor, target: torch.Tensor, transition_dim: int, weight: float) -> float:
    if weight <= 0:
        return 0.0
    batch_size = min(256, obs.shape[0])
    indices = torch.randint(0, obs.shape[0], (batch_size,), device=agent.device)
    batch_obs = obs[indices]
    batch_target = target[indices]

    if hasattr(agent, "encoder"):
        context = torch.zeros((batch_size, agent.config.context_size, transition_dim), dtype=torch.float32, device=agent.device)
        mean, log_std = agent.encoder(context)
        obs_z = torch.cat([batch_obs, mean], dim=-1)
        if agent.config.use_adapter:
            pred = agent.actor.deterministic(obs_z, context)
        else:
            pred = agent.actor.deterministic(obs_z)
        encoder_anchor = mean.pow(2).mean() + 0.01 * log_std.pow(2).mean()
        loss = weight * F.mse_loss(pred, batch_target) + 0.05 * encoder_anchor
        agent.actor_opt.zero_grad()
        agent.encoder_opt.zero_grad()
        loss.backward()
        agent.actor_opt.step()
        agent.encoder_opt.step()
        return float(loss.detach().cpu())

    pred = actor_prediction(agent, batch_obs, transition_dim)
    loss = weight * F.mse_loss(pred, batch_target)
    agent.actor_opt.zero_grad()
    loss.backward()
    agent.actor_opt.step()
    return float(loss.detach().cpu())


def git_revision() -> str:
    import subprocess

    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return "unknown"
    return result.stdout.strip()


def write_manifest(
    path: Path,
    args: argparse.Namespace,
    env: PaperLandingEnv,
    agent,
    model_path: Path,
    log_path: Path,
    elapsed_seconds: float,
) -> None:
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "git_revision": git_revision(),
        "command_args": vars(args),
        "python": sys.version.split()[0],
        "dependencies": {
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
        "environment": {
            "class": env.__class__.__name__,
            "frame_dt": env.frame_dt,
            "max_episode_steps": env.max_episode_steps,
            "close_threshold": list(env.close_threshold),
            "observation_dim": env.observation_space.shape[0],
            "observation_mode": env.observation_mode,
            "control_mode": env.control_mode,
            "reward_mode": env.reward_mode,
            "success_mode": env.success_mode,
            "start_mode": env.start_mode,
            "start_offset": list(env.start_offset),
            "task_speed_scale": env.task_speed_scale,
            "action_dim": env.action_space.shape[0],
            "workspace_size": list(env.params.workspace_size),
            "landing_board_size": list(env.params.landing_board_size),
            "paper_parameters": asdict(env.params),
        },
        "algorithm": {
            "name": args.algo,
            "device": str(agent.device),
            "config": asdict(agent.config),
        },
        "tasks": {
            "train": summarize_tasks(tasks_by_split("train")),
            "test": summarize_tasks(tasks_by_split("test")),
        },
        "artifacts": {
            "model": str(model_path),
            "best_model": str(Path(args.best_model) if args.best_model else Path(args.out_dir) / f"{args.algo}_best.pt"),
            "train_log": str(log_path),
            "eval_log": str(Path(args.eval_log) if args.eval_log else Path(args.log).with_name(f"{Path(args.log).stem}_eval.csv")),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["sac", "meta_sac", "adapter_sac", "adapter_meta_sac"], default="sac")
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--learning-starts", type=int, default=2_000)
    parser.add_argument("--updates-per-step", type=int, default=1)
    parser.add_argument("--update-every", type=int, default=1)
    parser.add_argument("--reward-scale", type=float, default=1.0)
    parser.add_argument("--exploration", choices=["random", "heuristic", "mixed"], default="mixed")
    parser.add_argument("--prelearning-policy", choices=["random", "policy", "heuristic"], default="random")
    parser.add_argument("--heuristic-prob", type=float, default=0.35)
    parser.add_argument("--action-noise", type=float, default=0.25)
    parser.add_argument("--bc-steps", type=int, default=0)
    parser.add_argument("--bc-reg-weight", type=float, default=0.0)
    parser.add_argument("--bc-reg-steps", type=int, default=1)
    parser.add_argument("--demo-replay-samples", type=int, default=0)
    parser.add_argument("--demo-updates", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--target-entropy", type=float, default=None)
    parser.add_argument("--alpha-lr", type=float, default=PAPER_PARAMS.learning_rates[0])
    parser.add_argument("--actor-lr", type=float, default=PAPER_PARAMS.learning_rates[0])
    parser.add_argument("--critic-lr", type=float, default=PAPER_PARAMS.learning_rates[1])
    parser.add_argument("--encoder-lr", type=float, default=PAPER_PARAMS.learning_rates[2])
    parser.add_argument("--adapter-lr", type=float, default=PAPER_PARAMS.learning_rates[3])
    parser.add_argument("--post-bc-actor-lr", type=float, default=-1.0)
    parser.add_argument("--post-bc-encoder-lr", type=float, default=-1.0)
    parser.add_argument("--post-bc-adapter-lr", type=float, default=-1.0)
    parser.add_argument("--fixed-alpha", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-dir", default="artifacts/paper_models")
    parser.add_argument("--log", default="artifacts/paper_results/train_log.csv")
    parser.add_argument("--manifest", default="")
    parser.add_argument("--observation-mode", choices=["paper", "extended"], default="paper")
    parser.add_argument("--control-mode", choices=["raw", "residual", "velocity", "cascade"], default="raw")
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
        help="Optional success mode for validation checkpoints; defaults to --success-mode.",
    )
    parser.add_argument("--start-mode", choices=["fixed", "near_platform"], default="fixed")
    parser.add_argument("--start-offset", default="")
    parser.add_argument("--task-speed-scale", type=float, default=1.0)
    parser.add_argument("--randomize-start", action="store_true")
    parser.add_argument("--train-task-names", default="")
    parser.add_argument("--eval-freq", type=int, default=0)
    parser.add_argument("--eval-split", choices=["train", "test"], default="train")
    parser.add_argument("--eval-task-names", default="")
    parser.add_argument("--eval-episodes", type=int, default=2)
    parser.add_argument("--eval-log", default="")
    parser.add_argument("--best-model", default="")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = PaperLandingEnv(
        task_split="train",
        sample_task_on_reset=True,
        observation_mode=args.observation_mode,
        control_mode=args.control_mode,
        reward_mode=args.reward_mode,
        success_mode=args.success_mode,
        start_mode=args.start_mode,
        start_offset=args.start_offset,
        task_speed_scale=args.task_speed_scale,
        task_names=parse_task_names(args.train_task_names),
    )
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    transition_dim = obs_dim + action_dim + 1 + obs_dim
    task_ids = task_id_map()

    if args.algo == "sac":
        agent = SACAgent(
            obs_dim,
            action_dim,
            SACConfig(
                device=args.device,
                alpha=args.alpha,
                automatic_entropy_tuning=not args.fixed_alpha,
                target_entropy=args.target_entropy,
                alpha_lr=args.alpha_lr,
                actor_lr=args.actor_lr,
                critic_lr=args.critic_lr,
            ),
        )
    elif args.algo == "adapter_sac":
        agent = AdapterOnlySACAgent(
            obs_dim,
            action_dim,
            transition_dim,
            MetaSACConfig(
                device=args.device,
                use_adapter=True,
                alpha=args.alpha,
                automatic_entropy_tuning=not args.fixed_alpha,
                target_entropy=args.target_entropy,
                alpha_lr=args.alpha_lr,
                actor_lr=args.actor_lr,
                critic_lr=args.critic_lr,
                encoder_lr=args.encoder_lr,
                adapter_lr=args.adapter_lr,
            ),
        )
    else:
        agent = MetaSACAgent(
            obs_dim,
            action_dim,
            transition_dim,
            MetaSACConfig(
                device=args.device,
                use_adapter=args.algo == "adapter_meta_sac",
                alpha=args.alpha,
                automatic_entropy_tuning=not args.fixed_alpha,
                target_entropy=args.target_entropy,
                alpha_lr=args.alpha_lr,
                actor_lr=args.actor_lr,
                critic_lr=args.critic_lr,
                encoder_lr=args.encoder_lr,
                adapter_lr=args.adapter_lr,
            ),
        )

    replay = ReplayBuffer(obs_dim, action_dim, capacity=max(100_000, args.timesteps + args.demo_replay_samples + 1))
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    model_dir = Path(args.out_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    eval_log_path = Path(args.eval_log) if args.eval_log else log_path.with_name(f"{log_path.stem}_eval.csv")
    best_model_path = Path(args.best_model) if args.best_model else model_dir / f"{args.algo}_best.pt"
    pretrain_actor(
        agent,
        obs_dim,
        action_dim,
        transition_dim,
        args.bc_steps,
        args.seed,
        args.observation_mode,
        args.control_mode,
        args.reward_mode,
        args.success_mode,
        args.start_mode,
        args.start_offset,
        args.task_speed_scale,
        args.train_task_names,
    )
    set_optimizer_lr(agent.actor_opt, args.post_bc_actor_lr)
    set_optimizer_lr(getattr(agent, "encoder_opt", None), args.post_bc_encoder_lr)
    set_optimizer_lr(getattr(agent, "adapter_opt", None), args.post_bc_adapter_lr)
    demo_added = seed_replay_with_heuristic(
        replay,
        args.demo_replay_samples,
        args.seed + 1234,
        args.observation_mode,
        args.control_mode,
        args.reward_mode,
        args.success_mode,
        args.start_mode,
        args.start_offset,
        args.task_speed_scale,
        args.train_task_names,
        args.reward_scale,
        task_ids,
    )
    if demo_added:
        print(f"demo_replay_samples={demo_added}")
    if args.demo_updates > 0 and len(replay) >= agent.config.batch_size:
        for update_index in range(args.demo_updates):
            losses = agent.update(replay)
            if update_index == 0 or (update_index + 1) % 500 == 0:
                print(
                    f"demo_update={update_index + 1} "
                    f"actor_loss={losses.get('actor_loss', 0.0):.6f} "
                    f"q1_loss={losses.get('q1_loss', 0.0):.6f}"
                )
    bc_obs_t = None
    bc_actions_t = None
    if args.bc_reg_weight > 0:
        bc_obs_np, bc_actions_np = collect_heuristic_pairs(
            4096,
            args.seed + 999,
            args.observation_mode,
            args.control_mode,
            args.reward_mode,
            args.success_mode,
            args.start_mode,
            args.start_offset,
            args.task_speed_scale,
            args.train_task_names,
        )
        bc_obs_t = torch.as_tensor(bc_obs_np, dtype=torch.float32, device=agent.device)
        bc_actions_t = torch.as_tensor(bc_actions_np, dtype=torch.float32, device=agent.device)

    obs, info = env.reset(seed=args.seed, options={"randomize_start": args.randomize_start})
    if hasattr(agent, "reset_context"):
        agent.reset_context()
    episode_return = 0.0
    episode_steps = 0
    episode_index = 0
    start_time = time.time()
    next_eval = args.eval_freq if args.eval_freq > 0 else None
    best_eval_score = -float("inf")

    eval_file = None
    eval_writer = None
    if args.eval_freq > 0:
        eval_log_path.parent.mkdir(parents=True, exist_ok=True)
        eval_file = eval_log_path.open("w", newline="")
        eval_writer = csv.DictWriter(
            eval_file,
            fieldnames=[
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
            ],
        )
        eval_writer.writeheader()

    with log_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "step",
                "episode",
                "task",
                "episode_steps",
                "episode_return",
                "success",
                "distance",
                "actor_loss",
                "q1_loss",
                "q2_loss",
                "kl_loss",
                "alpha_loss",
                "alpha",
                "bc_reg_loss",
            ],
        )
        writer.writeheader()

        for step in range(1, args.timesteps + 1):
            use_heuristic = False
            if args.exploration == "heuristic":
                use_heuristic = True
            elif args.exploration == "mixed":
                progress = min(1.0, step / max(args.timesteps, 1))
                heuristic_prob = args.heuristic_prob * (1.0 - 0.75 * progress)
                use_heuristic = np.random.rand() < heuristic_prob

            if use_heuristic:
                action = env.heuristic_action(obs)
                action = np.clip(action + np.random.normal(0.0, args.action_noise, size=action.shape), -1.0, 1.0)
            elif step < args.learning_starts:
                if args.prelearning_policy == "policy" and args.bc_steps > 0:
                    action = agent.act(obs)
                    action = np.clip(action + np.random.normal(0.0, args.action_noise, size=action.shape), -1.0, 1.0)
                elif args.prelearning_policy == "heuristic":
                    action = env.heuristic_action(obs)
                    action = np.clip(action + np.random.normal(0.0, args.action_noise, size=action.shape), -1.0, 1.0)
                else:
                    action = env.action_space.sample()
            else:
                action = agent.act(obs)

            next_obs, reward, terminated, truncated, next_info = env.step(action)
            done = terminated or truncated
            replay.add(obs, action, reward * args.reward_scale, next_obs, done, task_ids.get(info["task_name"], 0))
            if hasattr(agent, "observe_transition"):
                agent.observe_transition(obs, action, reward, next_obs)

            obs = next_obs
            info = next_info
            episode_return += float(reward)
            episode_steps += 1
            losses: dict[str, float] = {}

            if len(replay) >= max(args.learning_starts, agent.config.batch_size) and step % max(args.update_every, 1) == 0:
                for _ in range(args.updates_per_step):
                    losses = agent.update(replay)
                if bc_obs_t is not None and bc_actions_t is not None:
                    bc_losses = [
                        bc_regularization_step(agent, bc_obs_t, bc_actions_t, transition_dim, args.bc_reg_weight)
                        for _ in range(max(1, args.bc_reg_steps))
                    ]
                    losses["bc_reg_loss"] = float(np.mean(bc_losses))

            if next_eval is not None and step >= next_eval:
                while next_eval is not None and next_eval <= step:
                    next_eval += args.eval_freq
                eval_result = evaluate_agent(
                    agent,
                    args.algo,
                    step,
                    args.eval_split,
                    args.eval_task_names,
                    args.eval_episodes,
                    args.seed + 10_000,
                    args.observation_mode,
                    args.control_mode,
                    args.reward_mode,
                    args.success_mode,
                    args.eval_success_mode,
                    args.start_mode,
                    args.start_offset,
                    args.task_speed_scale,
                )
                saved_best = float(eval_result["score"]) > best_eval_score
                if saved_best:
                    best_eval_score = float(eval_result["score"])
                    agent.save(best_model_path, extra={"algo": args.algo, "timesteps": step, "best_eval_score": best_eval_score})
                if eval_writer is not None:
                    eval_writer.writerow({**eval_result, "saved_best": int(saved_best)})
                    eval_file.flush()
                elapsed = time.time() - start_time
                print(
                    f"eval step={step} split={args.eval_split} success={eval_result['success_rate']:.3f} "
                    f"return={eval_result['mean_return']:.1f} distance={eval_result['mean_distance']:.3f} elapsed={elapsed:.1f}s"
                )

            if done:
                writer.writerow(
                    {
                        "step": step,
                        "episode": episode_index,
                        "task": info["task_name"],
                        "episode_steps": episode_steps,
                        "episode_return": f"{episode_return:.6f}",
                        "success": int(bool(info["success"])),
                        "distance": f"{info['distance']:.6f}",
                        "actor_loss": f"{losses.get('actor_loss', 0.0):.6f}",
                        "q1_loss": f"{losses.get('q1_loss', 0.0):.6f}",
                        "q2_loss": f"{losses.get('q2_loss', 0.0):.6f}",
                        "kl_loss": f"{losses.get('kl_loss', 0.0):.6f}",
                        "alpha_loss": f"{losses.get('alpha_loss', 0.0):.6f}",
                        "alpha": f"{losses.get('alpha', args.alpha):.6f}",
                        "bc_reg_loss": f"{losses.get('bc_reg_loss', 0.0):.6f}",
                    }
                )
                if episode_index % 10 == 0:
                    elapsed = time.time() - start_time
                    print(
                        f"step={step} episode={episode_index} task={info['task_name']} "
                        f"return={episode_return:.1f} success={info['success']} "
                        f"distance={info['distance']:.3f} elapsed={elapsed:.1f}s"
                    )
                episode_index += 1
                obs, info = env.reset(options={"randomize_start": args.randomize_start})
                if hasattr(agent, "reset_context"):
                    agent.reset_context()
                episode_return = 0.0
                episode_steps = 0

    if eval_file is not None:
        eval_file.close()

    save_path = model_dir / f"{args.algo}_{args.timesteps}_steps.pt"
    agent.save(save_path, extra={"algo": args.algo, "timesteps": args.timesteps, "seed": args.seed})
    manifest_path = Path(args.manifest) if args.manifest else model_dir / f"{args.algo}_{args.timesteps}_manifest.json"
    write_manifest(manifest_path, args, env, agent, save_path, log_path, time.time() - start_time)
    env.close()
    print(f"saved={save_path}")
    print(f"log={log_path}")
    print(f"manifest={manifest_path}")


if __name__ == "__main__":
    main()
