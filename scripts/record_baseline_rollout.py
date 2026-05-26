#!/usr/bin/env python3
"""Record an SB3 baseline rollout in the paper-style landing environment."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from stable_baselines3 import DDPG, PPO, SAC, TD3

from meta_landing.envs import PaperLandingEnv
from meta_landing.paper_config import PAPER_PARAMS


ALGORITHMS = {
    "ppo": PPO,
    "sac": SAC,
    "td3": TD3,
    "ddpg": DDPG,
}


def annotate(frame, text: str) -> Image.Image:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle((8, 8, 430, 66), fill=(255, 255, 255))
    draw.text((16, 16), text, fill=(0, 0, 0))
    return image


def trajectory_row(env: PaperLandingEnv, step: int, reward: float, info: dict) -> dict[str, float | int | bool]:
    t = step * env.frame_dt
    platform_pos = env._platform_position()
    platform_vel = env._platform_velocity()
    return {
        "step": step,
        "time": t,
        "drone_x": float(env.drone_pos[0]),
        "drone_y": float(env.drone_pos[1]),
        "drone_z": float(env.drone_pos[2]),
        "drone_vx": float(env.drone_vel[0]),
        "drone_vy": float(env.drone_vel[1]),
        "drone_vz": float(env.drone_vel[2]),
        "platform_x": float(platform_pos[0]),
        "platform_y": float(platform_pos[1]),
        "platform_z": float(platform_pos[2]),
        "platform_vx": float(platform_vel[0]),
        "platform_vy": float(platform_vel[1]),
        "platform_vz": float(platform_vel[2]),
        "distance": float(info["distance"]),
        "horizontal_distance": float(info["horizontal_distance"]),
        "vertical_distance": float(info["vertical_distance"]),
        "relative_horizontal_speed": float(info.get("relative_horizontal_speed", 0.0)),
        "relative_vertical_speed": float(info.get("relative_vertical_speed", 0.0)),
        "reward": float(reward),
        "success": bool(info["success"]),
        "collision": bool(info["collision"]),
    }


def write_trajectory_csv(rows: list[dict[str, float | int | bool]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_trajectory_plot(rows: list[dict[str, float | int | bool]], out: Path, title: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7.2, 5.4))
    ax = fig.add_subplot(111, projection="3d")
    stride = max(1, len(rows) // 80)
    platform_x = [float(row["platform_x"]) for row in rows]
    platform_y = [float(row["platform_y"]) for row in rows]
    platform_z = [float(row["platform_z"]) for row in rows]
    ax.scatter(
        platform_x[::stride],
        platform_y[::stride],
        platform_z[::stride],
        label="moving platform samples",
        color="royalblue",
        s=16,
        alpha=0.78,
        depthshade=False,
    )
    ax.plot(
        [float(row["drone_x"]) for row in rows],
        [float(row["drone_y"]) for row in rows],
        [float(row["drone_z"]) for row in rows],
        label="UAV",
        color="orangered",
        linewidth=2.0,
    )
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=ALGORITHMS, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--task", default="test_line_mid")
    parser.add_argument("--out", default="artifacts/capstone_improved/videos/rollout.gif")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--frame-skip", type=int, default=2)
    parser.add_argument("--trajectory-csv", default="")
    parser.add_argument("--trajectory-plot", default="")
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
    parser.add_argument("--randomize-start", action="store_true")
    args = parser.parse_args()

    model = ALGORITHMS[args.algo].load(args.model, device=args.device)
    env = PaperLandingEnv(
        task_name=args.task,
        observation_mode=args.observation_mode,
        control_mode=args.control_mode,
        residual_scale=args.residual_scale,
        reward_mode=args.reward_mode,
        success_mode=args.success_mode,
        start_mode=args.start_mode,
        start_offset=args.start_offset,
        task_speed_scale=args.task_speed_scale,
        attitude_scale=args.attitude_scale,
        render_mode="rgb_array",
    )
    obs, info = env.reset(options={"randomize_start": args.randomize_start})
    frames: list[Image.Image] = []
    trajectory_rows = [trajectory_row(env, 0, 0.0, info)]
    total_reward = 0.0
    final_info = info

    for step in range(env.max_episode_steps):
        if step % args.frame_skip == 0:
            frames.append(
                annotate(
                    env.render(),
                    f"{args.algo.upper()} | {args.task}\nstep={step} dist={final_info['distance']:.3f}",
                )
            )
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, final_info = env.step(action)
        total_reward += float(reward)
        trajectory_rows.append(trajectory_row(env, step + 1, float(reward), final_info))
        if terminated or truncated:
            frames.append(
                annotate(
                    env.render(),
                    f"{args.algo.upper()} | {args.task}\n"
                    f"step={step + 1} success={final_info['success']} dist={final_info['distance']:.3f}",
                )
            )
            break

    env.close()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(1000 / 25 * args.frame_skip)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0, optimize=True)
    if args.trajectory_csv:
        write_trajectory_csv(trajectory_rows, Path(args.trajectory_csv))
    if args.trajectory_plot:
        write_trajectory_plot(trajectory_rows, Path(args.trajectory_plot), f"{args.algo.upper()} 3D Landing Trajectory")
    print(
        f"saved={out} frames={len(frames)} steps={step + 1} "
        f"success={final_info['success']} distance={final_info['distance']:.3f} return={total_reward:.1f}"
    )


if __name__ == "__main__":
    main()
