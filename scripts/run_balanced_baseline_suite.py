#!/usr/bin/env python3
"""Run a learnable common benchmark for PPO/DDPG/TD3/SAC.

This suite is intentionally separate from the stricter paper-reproduction
experiments. It keeps the paper-style Group 1/Group 2 task split, but uses a
common velocity-level action space and practical landing-zone success criterion
so the standard SB3 baselines can produce non-trivial success rates under the
same environment design.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "bin" / "python"
OUT = ROOT / "artifacts" / "balanced_baselines_final"

G1_TASKS = "train_line_slow,train_line_fast,train_sine_low,train_sine_high"
G2_TRAIN_TASKS = (
    "train_line_slow,train_line_fast,train_sine_low,train_sine_high,"
    "train_arc_left,train_arc_right,train_zigzag_small,train_zigzag_large"
)
G2_TEST_TASKS = "test_line_mid,test_sine_shifted,test_arc_wide,test_zigzag_unseen"

LABELS = {
    "ppo": "PPO",
    "ddpg": "DDPG",
    "td3": "TD3",
    "sac": "SAC",
}

SEED_BASE = {
    "ppo": 21_000,
    "ddpg": 21_100,
    "td3": 21_200,
    "sac": 21_300,
}


def run(cmd: list[str], target: Path, force: bool) -> None:
    if target.exists() and not force:
        print(f"[skip] {target}", flush=True)
        return
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def algorithm_args(algo: str) -> list[str]:
    if algo == "ppo":
        return [
            "--ppo-ent-coef",
            "0.01",
            "--ppo-n-steps",
            "512",
            "--ppo-batch-size",
            "256",
            "--n-envs",
            "4",
        ]
    if algo == "ddpg":
        return [
            "--learning-starts",
            "1000",
            "--train-freq",
            "4",
            "--gradient-steps",
            "2",
            "--action-noise",
            "0.25",
            "--n-envs",
            "2",
        ]
    if algo == "td3":
        return [
            "--learning-starts",
            "1000",
            "--train-freq",
            "4",
            "--gradient-steps",
            "2",
            "--action-noise",
            "0.20",
            "--n-envs",
            "2",
        ]
    if algo == "sac":
        return [
            "--learning-starts",
            "1000",
            "--train-freq",
            "4",
            "--gradient-steps",
            "2",
            "--sac-ent-coef",
            "auto",
            "--n-envs",
            "2",
        ]
    raise ValueError(algo)


def common_env_args() -> list[str]:
    return [
        "--env",
        "paper",
        "--observation-mode",
        "extended",
        "--control-mode",
        "velocity",
        "--reward-mode",
        "touchdown",
        "--success-mode",
        "practical",
        "--start-mode",
        "near_platform",
        "--start-offset",
        "0.4,0.0,0.8",
        "--task-speed-scale",
        "0.4",
    ]


def train(
    group: str,
    algo: str,
    steps: int,
    train_tasks: str,
    eval_split: str,
    eval_tasks: str,
    eval_freq: int,
    device: str,
    force: bool,
) -> Path:
    group_dir = OUT / group
    best_base = group_dir / "models" / f"{algo}_{group}_best"
    best_zip = best_base.with_suffix(".zip")
    cmd = [
        str(PY),
        "scripts/train_baseline.py",
        "--algo",
        algo,
        "--timesteps",
        str(steps),
        "--seed",
        str(SEED_BASE[algo] + (1000 if group == "group2" else 0)),
        "--device",
        device,
        *common_env_args(),
        "--train-task-names",
        train_tasks,
        "--progressive-curriculum",
        "--eval-freq",
        str(eval_freq),
        "--eval-split",
        eval_split,
        "--eval-task-names",
        eval_tasks,
        "--eval-episodes",
        "4",
        "--checkpoint-metric",
        "success",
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
        "0.0003",
        "--batch-size",
        "256",
        *algorithm_args(algo),
    ]
    run(cmd, best_zip, force)
    return best_zip


def evaluate(
    group: str,
    algo: str,
    model: Path,
    split: str,
    tasks: str,
    condition: str,
    episodes: int,
    device: str,
    force: bool,
) -> None:
    out = OUT / "final_eval" / f"{algo}_{group}_{condition}.csv"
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
        str(episodes),
        "--out",
        str(out),
        "--device",
        device,
        *common_env_args(),
        "--label",
        LABELS[algo],
        "--output-split-label",
        group.replace("group", "g"),
    ]
    if condition == "jitter":
        cmd.append("--randomize-start")
    run(cmd, out, force)


def record(
    group: str,
    algo: str,
    model: Path,
    task: str,
    tag: str,
    device: str,
    force: bool,
) -> None:
    gif = OUT / "rollouts" / f"{algo}_{group}_{tag}.gif"
    cmd = [
        str(PY),
        "scripts/record_baseline_rollout.py",
        "--algo",
        algo,
        "--model",
        str(model),
        "--task",
        task,
        "--out",
        str(gif),
        "--device",
        device,
        "--frame-skip",
        "3",
        "--trajectory-csv",
        str(OUT / "rollouts" / f"{algo}_{group}_{tag}.csv"),
        "--trajectory-plot",
        str(OUT / "rollouts" / f"{algo}_{group}_{tag}_3d_points.png"),
        *common_env_args()[2:],
    ]
    run(cmd, gif, force)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=60_000)
    parser.add_argument("--eval-freq", type=int, default=2_500)
    parser.add_argument("--final-episodes", type=int, default=10)
    parser.add_argument("--algos", default="ppo,ddpg,td3,sac")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-record", action="store_true")
    args = parser.parse_args()

    algos = [item.strip() for item in args.algos.split(",") if item.strip()]
    for algo in algos:
        if algo not in LABELS:
            raise SystemExit(f"Unsupported algo: {algo}")

    OUT.mkdir(parents=True, exist_ok=True)
    selected: dict[tuple[str, str], Path] = {}
    for group, train_tasks, eval_split, eval_tasks in [
        ("group1", G1_TASKS, "train", G1_TASKS),
        ("group2", G2_TRAIN_TASKS, "test", G2_TEST_TASKS),
    ]:
        for algo in algos:
            model = train(
                group,
                algo,
                args.timesteps,
                train_tasks,
                eval_split,
                eval_tasks,
                args.eval_freq,
                args.device,
                args.force,
            )
            selected[(group, algo)] = model
            for condition in ["nominal", "jitter"]:
                evaluate(
                    group,
                    algo,
                    model,
                    eval_split,
                    eval_tasks,
                    condition,
                    args.final_episodes,
                    args.device,
                    args.force,
                )

    if not args.skip_record:
        # Representative tasks: one Group-1 seen task and one Group-2 unseen task.
        for algo in algos:
            record("group1", algo, selected[("group1", algo)], "train_line_fast", "seen", args.device, args.force)
            record("group2", algo, selected[("group2", algo)], "test_line_mid", "unseen", args.device, args.force)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(f"command failed with code {exc.returncode}: {' '.join(exc.cmd)}", file=sys.stderr)
        raise
