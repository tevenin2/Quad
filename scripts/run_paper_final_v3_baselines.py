#!/usr/bin/env python3
"""Add PPO/DDPG/TD3 baselines to the final paper-aligned package."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "bin" / "python"
OUT = ROOT / "artifacts" / "paper_final_v3"

G1_TASKS = "train_line_slow,train_line_fast,train_sine_low,train_sine_high"
G2_TRAIN_TASKS = (
    "train_line_slow,train_line_fast,train_sine_low,train_sine_high,"
    "train_arc_left,train_arc_right,train_zigzag_small,train_zigzag_large"
)
G2_TEST_TASKS = "test_line_mid,test_sine_shifted,test_arc_wide,test_zigzag_unseen"

LABELS = {"ppo": "PPO", "ddpg": "DDPG", "td3": "TD3"}


def run(cmd: list[str], target: Path, force: bool) -> None:
    if target.exists() and not force:
        print(f"[skip] {target}", flush=True)
        return
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def train(group: str, algo: str, steps: int, train_tasks: str, eval_split: str, eval_tasks: str, eval_freq: int, force: bool) -> Path:
    group_dir = OUT / group
    best_base = group_dir / "models" / f"{algo}_best"
    best_zip = best_base.with_suffix(".zip")
    cmd = [
        str(PY),
        "scripts/train_baseline.py",
        "--algo",
        algo,
        "--timesteps",
        str(steps),
        "--seed",
        str(14_000 + {"ppo": 0, "ddpg": 1, "td3": 2}[algo] + (100 if group == "group2" else 0)),
        "--device",
        "cuda",
        "--env",
        "paper",
        "--observation-mode",
        "extended",
        "--control-mode",
        "cascade",
        "--reward-mode",
        "paper_shaped",
        "--success-mode",
        "landing_zone",
        "--start-mode",
        "near_platform",
        "--start-offset",
        "0.8,0.0,2.4",
        "--task-speed-scale",
        "0.6",
        "--train-task-names",
        train_tasks,
        "--eval-freq",
        str(eval_freq),
        "--eval-split",
        eval_split,
        "--eval-task-names",
        eval_tasks,
        "--eval-episodes",
        "4",
        "--out-dir",
        str(group_dir / "models"),
        "--train-log",
        str(group_dir / "logs" / f"{algo}_train.csv"),
        "--eval-log",
        str(group_dir / "logs" / f"{algo}_eval.csv"),
        "--best-model",
        str(best_base),
        "--manifest",
        str(group_dir / "manifests" / f"{algo}_manifest.json"),
        "--learning-rate",
        "0.0002",
        "--batch-size",
        "256",
    ]
    if algo == "ppo":
        cmd.extend(["--ppo-ent-coef", "0.01", "--ppo-n-steps", "512", "--ppo-batch-size", "256", "--n-envs", "4"])
    else:
        cmd.extend(
            [
                "--learning-starts",
                "1000",
                "--train-freq",
                "8",
                "--gradient-steps",
                "1",
                "--action-noise",
                "0.15",
                "--n-envs",
                "2",
            ]
        )
    run(cmd, best_zip, force)
    return best_zip


def evaluate(group: str, algo: str, model: Path, split: str, tasks: str, force: bool) -> None:
    out = OUT / group / "evaluations" / f"{algo}_{split}.csv"
    cmd = [
        str(PY),
        "scripts/evaluate_policy.py",
        "--algo",
        algo,
        "--model",
        str(model),
        "--split",
        split,
        "--task-names",
        tasks,
        "--episodes",
        "10",
        "--out",
        str(out),
        "--device",
        "cuda",
        "--env",
        "paper",
        "--observation-mode",
        "extended",
        "--control-mode",
        "cascade",
        "--reward-mode",
        "paper_shaped",
        "--success-mode",
        "landing_zone",
        "--start-mode",
        "near_platform",
        "--start-offset",
        "0.8,0.0,2.4",
        "--task-speed-scale",
        "0.6",
        "--label",
        LABELS[algo],
        "--output-split-label",
        split,
    ]
    run(cmd, out, force)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group1-steps", type=int, default=135_000)
    parser.add_argument("--group2-steps", type=int, default=400_000)
    parser.add_argument("--eval-freq-g1", type=int, default=2_500)
    parser.add_argument("--eval-freq-g2", type=int, default=5_000)
    parser.add_argument("--algos", default="ppo,ddpg,td3")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    algos = [item.strip() for item in args.algos.split(",") if item.strip()]
    for algo in algos:
        model = train("group1", algo, args.group1_steps, G1_TASKS, "train", G1_TASKS, args.eval_freq_g1, args.force)
        evaluate("group1", algo, model, "train", G1_TASKS, args.force)
    for algo in algos:
        model = train("group2", algo, args.group2_steps, G2_TRAIN_TASKS, "test", G2_TEST_TASKS, args.eval_freq_g2, args.force)
        evaluate("group2", algo, model, "test", G2_TEST_TASKS, args.force)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(f"command failed with code {exc.returncode}: {' '.join(exc.cmd)}", file=sys.stderr)
        raise
