#!/usr/bin/env python3
"""Evaluate directly implemented agents on train/test task splits."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from meta_landing.algorithms import AdapterOnlySACAgent, MetaSACAgent, SACAgent
from meta_landing.envs import PaperLandingEnv
from meta_landing.paper_config import PAPER_PARAMS
from meta_landing.trajectories import tasks_by_split

PAPER_HORIZONTAL_SUCCESS_THRESHOLD = float(np.linalg.norm(PAPER_PARAMS.close_threshold[:2]))


def load_agent(algo: str, model_path: str, env: PaperLandingEnv, device: str):
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    if algo == "sac":
        return SACAgent.load(model_path, obs_dim, action_dim, device=device)
    if algo == "adapter_sac":
        return AdapterOnlySACAgent.load(model_path, device=device)
    return MetaSACAgent.load(model_path, device=device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["heuristic", "sac", "meta_sac", "adapter_sac", "adapter_meta_sac"], default="heuristic")
    parser.add_argument("--model", default="")
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--out", default="artifacts/paper_results/eval.csv")
    parser.add_argument("--device", default="cpu")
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
    parser.add_argument("--start-offset", default="")
    parser.add_argument("--task-speed-scale", type=float, default=1.0)
    parser.add_argument("--randomize-start", action="store_true")
    parser.add_argument("--label", default="", help="Display name written to the algo column.")
    parser.add_argument("--task-names", default="", help="Comma-separated task names to evaluate.")
    args = parser.parse_args()

    selected_tasks = tasks_by_split(args.split)
    if args.task_names:
        names = {item.strip() for item in args.task_names.split(",") if item.strip()}
        selected_tasks = [task for task in selected_tasks if task.name in names]
    if not selected_tasks:
        raise SystemExit("No tasks selected for evaluation")

    probe_env = PaperLandingEnv(
        task_name=selected_tasks[0].name,
        observation_mode=args.observation_mode,
        control_mode=args.control_mode,
        residual_scale=args.residual_scale,
        reward_mode=args.reward_mode,
        success_mode=args.success_mode,
        start_mode=args.start_mode,
        start_offset=args.start_offset,
        task_speed_scale=args.task_speed_scale,
    )
    agent = None
    if args.algo != "heuristic":
        if not args.model:
            raise SystemExit("--model is required unless --algo heuristic")
        agent = load_agent(args.algo, args.model, probe_env, args.device)
    probe_env.close()

    output_algo = args.label or args.algo
    rows = []
    for task in selected_tasks:
        for episode in range(args.episodes):
            env = PaperLandingEnv(
                task_name=task.name,
                observation_mode=args.observation_mode,
                control_mode=args.control_mode,
                residual_scale=args.residual_scale,
                reward_mode=args.reward_mode,
                success_mode=args.success_mode,
                start_mode=args.start_mode,
                start_offset=args.start_offset,
                task_speed_scale=args.task_speed_scale,
            )
            obs, info = env.reset(seed=episode, options={"randomize_start": args.randomize_start})
            if agent and hasattr(agent, "reset_context"):
                agent.reset_context()
            total_reward = 0.0
            final_info = info
            for step in range(env.max_episode_steps):
                if args.algo == "heuristic":
                    action = env.heuristic_action(obs)
                else:
                    action = agent.act(obs, deterministic=True)
                next_obs, reward, terminated, truncated, final_info = env.step(action)
                if agent and hasattr(agent, "observe_transition"):
                    agent.observe_transition(obs, action, reward, next_obs)
                obs = next_obs
                total_reward += float(reward)
                if terminated or truncated:
                    break
            rows.append(
                {
                    "algo": output_algo,
                    "split": args.split,
                    "task": task.name,
                    "episode": episode,
                    "steps": step + 1,
                    "success": int(bool(final_info["success"])),
                    "paper_horizontal_success": int(
                        float(final_info["horizontal_distance"]) <= PAPER_HORIZONTAL_SUCCESS_THRESHOLD
                    ),
                    "collision": int(bool(final_info["collision"])),
                    "distance": f"{final_info['distance']:.6f}",
                    "horizontal_distance": f"{final_info['horizontal_distance']:.6f}",
                    "vertical_distance": f"{final_info['vertical_distance']:.6f}",
                    "relative_horizontal_speed": f"{final_info.get('relative_horizontal_speed', 0.0):.6f}",
                    "relative_vertical_speed": f"{final_info.get('relative_vertical_speed', 0.0):.6f}",
                    "return": f"{total_reward:.6f}",
                    "observation_mode": args.observation_mode,
                    "control_mode": args.control_mode,
                    "reward_mode": args.reward_mode,
                    "success_mode": args.success_mode,
                    "task_speed_scale": args.task_speed_scale,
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
    mean_return = sum(float(row["return"]) for row in rows) / len(rows)
    print(
        f"saved={out} episodes={len(rows)} success_rate={success_rate:.3f} "
        f"paper_horizontal_success_rate={paper_success_rate:.3f} "
        f"mean_distance={mean_distance:.3f} mean_return={mean_return:.1f}"
    )


if __name__ == "__main__":
    main()
