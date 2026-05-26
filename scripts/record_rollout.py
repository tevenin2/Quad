#!/usr/bin/env python3
"""Record a landing rollout as an animated GIF."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from PIL import Image, ImageDraw
from stable_baselines3 import DDPG, PPO, SAC, TD3

from meta_landing.envs import DroneLandingEnv


ALGORITHMS = {
    "ppo": PPO,
    "sac": SAC,
    "td3": TD3,
    "ddpg": DDPG,
}


def heuristic_action(obs: np.ndarray) -> np.ndarray:
    rel_pos = obs[12:15]
    rel_vel = obs[15:18]
    cmd = 0.9 * rel_pos + 0.2 * rel_vel
    return np.clip(np.array([cmd[0], cmd[1], cmd[2], 0.0], dtype=np.float32), -1.0, 1.0)


def annotate(frame: np.ndarray, text: str) -> Image.Image:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle((8, 8, 360, 62), fill=(255, 255, 255))
    draw.text((16, 16), text, fill=(0, 0, 0))
    return image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=[*ALGORITHMS, "heuristic"], default="heuristic")
    parser.add_argument("--model", default="")
    parser.add_argument("--task", default="test_line_mid")
    parser.add_argument("--out", default="videos/landing_success.gif")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--frame-skip", type=int, default=2)
    args = parser.parse_args()

    model = None
    if args.algo != "heuristic":
        if not args.model:
            raise SystemExit("--model is required for learned policies")
        model = ALGORITHMS[args.algo].load(args.model, device=args.device)

    env = DroneLandingEnv(task_name=args.task)
    obs, info = env.reset()
    frames: list[Image.Image] = []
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
        if model is None:
            action = heuristic_action(obs)
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, final_info = env.step(action)
        total_reward += float(reward)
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
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    print(
        f"saved={out} frames={len(frames)} steps={step + 1} "
        f"success={final_info['success']} distance={final_info['distance']:.3f} return={total_reward:.1f}"
    )


if __name__ == "__main__":
    main()

