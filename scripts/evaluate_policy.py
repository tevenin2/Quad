#!/usr/bin/env python3
"""Evaluate a trained policy or a simple heuristic on held-out landing tasks."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from stable_baselines3 import DDPG, PPO, SAC, TD3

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


def heuristic_action(obs: np.ndarray) -> np.ndarray:
    rel_pos = obs[12:15]
    rel_vel = obs[15:18]
    cmd = 0.9 * rel_pos + 0.2 * rel_vel
    return np.clip(np.array([cmd[0], cmd[1], cmd[2], 0.0], dtype=np.float32), -1.0, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=[*ALGORITHMS, "heuristic"], default="heuristic")
    parser.add_argument("--model", default="")
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--out", default="results/evaluation.csv")
    parser.add_argument("--device", default="cpu")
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
    parser.add_argument("--start-mode", choices=["fixed", "near_platform"], default="fixed")
    parser.add_argument("--start-offset", default="", help="Relative start offset x,y,z when --start-mode near_platform.")
    parser.add_argument("--task-speed-scale", type=float, default=1.0)
    parser.add_argument("--attitude-scale", type=float, default=1.0)
    parser.add_argument("--task-families", default="", help="Comma-separated task families to evaluate, e.g. line,sine.")
    parser.add_argument("--task-names", default="", help="Comma-separated task names to evaluate.")
    parser.add_argument("--randomize-start", action="store_true")
    parser.add_argument("--output-split-label", default="")
    parser.add_argument("--label", default="", help="Display name written to the algo column.")
    args = parser.parse_args()

    model = None
    if args.algo != "heuristic":
        if not args.model:
            raise SystemExit("--model is required for learned policies")
        model = ALGORITHMS[args.algo].load(args.model, device=args.device)

    output_algo = args.label or args.algo
    rows = []
    selected_tasks = tasks_by_split(args.split)
    if args.task_families:
        families = {item.strip() for item in args.task_families.split(",") if item.strip()}
        selected_tasks = [task for task in selected_tasks if task.family in families]
    if args.task_names:
        names = {item.strip() for item in args.task_names.split(",") if item.strip()}
        selected_tasks = [task for task in selected_tasks if task.name in names]
    if not selected_tasks:
        raise SystemExit("No tasks selected for evaluation")

    for task in selected_tasks:
        for episode in range(args.episodes):
            env = (
                PaperLandingEnv(
                    task_name=task.name,
                    observation_mode=args.observation_mode,
                    control_mode=args.control_mode,
                    residual_scale=args.residual_scale,
                    reward_mode=args.reward_mode,
                    success_mode=args.success_mode,
                    start_mode=args.start_mode,
                    start_offset=args.start_offset,
                    task_speed_scale=args.task_speed_scale,
                    attitude_scale=args.attitude_scale,
                )
                if args.env == "paper"
                else DroneLandingEnv(task_name=task.name)
            )
            if args.env == "paper":
                obs, info = env.reset(seed=episode, options={"randomize_start": args.randomize_start})
            else:
                obs, info = env.reset(seed=episode)
            total_reward = 0.0
            for step in range(env.max_episode_steps):
                if model is None:
                    action = env.heuristic_action(obs) if args.env == "paper" else heuristic_action(obs)
                else:
                    action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                if terminated or truncated:
                    break
            rows.append(
                {
                    "algo": output_algo,
                    "split": args.output_split_label or args.split,
                    "task": task.name,
                    "episode": episode,
                    "steps": step + 1,
                    "success": int(bool(info["success"])),
                    "paper_horizontal_success": int(
                        float(info["horizontal_distance"]) <= PAPER_HORIZONTAL_SUCCESS_THRESHOLD
                    ),
                    "collision": int(bool(info["collision"])),
                    "distance": f"{info['distance']:.6f}",
                    "horizontal_distance": f"{info['horizontal_distance']:.6f}",
                    "vertical_distance": f"{info['vertical_distance']:.6f}",
                    "relative_horizontal_speed": f"{info.get('relative_horizontal_speed', 0.0):.6f}",
                    "relative_vertical_speed": f"{info.get('relative_vertical_speed', 0.0):.6f}",
                    "return": f"{total_reward:.6f}",
                    "observation_mode": args.observation_mode if args.env == "paper" else "velocity",
                    "control_mode": args.control_mode if args.env == "paper" else "raw",
                    "residual_scale": args.residual_scale if args.env == "paper" else 0.0,
                    "reward_mode": args.reward_mode if args.env == "paper" else "velocity",
                    "success_mode": args.success_mode if args.env == "paper" else "strict",
                    "start_mode": args.start_mode if args.env == "paper" else "fixed",
                    "start_offset": args.start_offset if args.env == "paper" else "",
                    "task_speed_scale": args.task_speed_scale if args.env == "paper" else 1.0,
                    "attitude_scale": args.attitude_scale if args.env == "paper" else 1.0,
                }
            )
            env.close()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    success_rate = sum(row["success"] for row in rows) / len(rows)
    paper_success_rate = sum(row["paper_horizontal_success"] for row in rows) / len(rows)
    mean_distance = sum(float(row["distance"]) for row in rows) / len(rows)
    print(
        f"saved={out} episodes={len(rows)} success_rate={success_rate:.3f} "
        f"paper_horizontal_success_rate={paper_success_rate:.3f} mean_distance={mean_distance:.3f}"
    )


if __name__ == "__main__":
    main()
