#!/usr/bin/env python3
"""Run the paper-reproduction training/evaluation suite.

This runner intentionally writes to a new artifact directory so older study
outputs stay available but the final reproduction package remains clean.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "bin" / "python"
OUT = ROOT / "artifacts" / "paper_reproduction_v2"

G1_TRAIN = "train_line_slow,train_line_fast,train_sine_low,train_sine_high"
G2_TRAIN = "train_line_slow,train_line_fast,train_sine_low,train_sine_high,train_arc_left,train_arc_right,train_zigzag_small,train_zigzag_large"
G2_TEST = "test_line_mid,test_arc_wide,test_sine_shifted,test_zigzag_unseen"


def run(cmd: list[str], target: Path) -> None:
    if target.exists():
        print(f"[skip] {target}")
        return
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def train_baseline(group: str, algo: str, train_tasks: str, eval_split: str, eval_tasks: str) -> None:
    group_dir = OUT / group
    model_path = group_dir / "models" / f"{algo}_{group}_paper_best.zip"
    cmd = [
        str(PY),
        "scripts/train_baseline.py",
        "--algo",
        algo,
        "--timesteps",
        "135000",
        "--seed",
        "2026",
        "--device",
        "cuda",
        "--env",
        "paper",
        "--observation-mode",
        "paper",
        "--control-mode",
        "raw",
        "--reward-mode",
        "paper",
        "--success-mode",
        "strict",
        "--train-task-names",
        train_tasks,
        "--eval-freq",
        "10000",
        "--eval-split",
        eval_split,
        "--eval-task-names",
        eval_tasks,
        "--eval-episodes",
        "3",
        "--out-dir",
        str(group_dir / "models"),
        "--train-log",
        str(group_dir / "logs" / f"{algo}_{group}_train.csv"),
        "--eval-log",
        str(group_dir / "logs" / f"{algo}_{group}_eval.csv"),
        "--best-model",
        str(group_dir / "models" / f"{algo}_{group}_paper_best"),
        "--manifest",
        str(group_dir / "manifests" / f"{algo}_{group}_manifest.json"),
        "--learning-rate",
        "0.0002",
    ]
    if algo in {"ddpg", "td3"}:
        cmd.extend(["--action-noise", "0.18"])
    if algo == "ppo":
        cmd.extend(["--ppo-ent-coef", "0.005"])
    run(cmd, model_path)


def train_meta(group: str, algo: str, train_tasks: str, eval_split: str, eval_tasks: str) -> None:
    group_dir = OUT / group
    model_path = group_dir / "direct_models" / f"{algo}_{group}_best.pt"
    cmd = [
        str(PY),
        "scripts/train_paper.py",
        "--algo",
        algo,
        "--timesteps",
        "135000",
        "--learning-starts",
        "2000",
        "--updates-per-step",
        "1",
        "--update-every",
        "4",
        "--exploration",
        "random",
        "--seed",
        "2026",
        "--device",
        "cuda",
        "--out-dir",
        str(group_dir / "direct_models"),
        "--log",
        str(group_dir / "logs" / f"{algo}_{group}_train.csv"),
        "--manifest",
        str(group_dir / "manifests" / f"{algo}_{group}_manifest.json"),
        "--observation-mode",
        "paper",
        "--control-mode",
        "raw",
        "--reward-mode",
        "paper",
        "--success-mode",
        "strict",
        "--train-task-names",
        train_tasks,
        "--eval-freq",
        "10000",
        "--eval-split",
        eval_split,
        "--eval-task-names",
        eval_tasks,
        "--eval-episodes",
        "3",
        "--eval-log",
        str(group_dir / "logs" / f"{algo}_{group}_eval.csv"),
        "--best-model",
        str(model_path),
    ]
    run(cmd, model_path)


def evaluate_baseline(group: str, algo: str, split: str, task_names: str) -> None:
    group_dir = OUT / group
    out = group_dir / "evaluations" / f"{algo}_{group}_{split}_strict.csv"
    model = group_dir / "models" / f"{algo}_{group}_paper_best.zip"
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
        task_names,
        "--episodes",
        "10",
        "--out",
        str(out),
        "--device",
        "cuda",
        "--env",
        "paper",
        "--observation-mode",
        "paper",
        "--control-mode",
        "raw",
        "--reward-mode",
        "paper",
        "--success-mode",
        "strict",
        "--label",
        algo.upper(),
        "--output-split-label",
        split,
    ]
    run(cmd, out)


def evaluate_meta(group: str, algo: str, split: str, task_names: str) -> None:
    group_dir = OUT / group
    out = group_dir / "evaluations" / f"{algo}_{group}_{split}_strict.csv"
    model = group_dir / "direct_models" / f"{algo}_{group}_best.pt"
    # evaluate_paper uses all tasks by split, so task filtering for direct
    # models is handled in the package builder from raw output if needed.
    cmd = [
        str(PY),
        "scripts/evaluate_paper.py",
        "--algo",
        algo,
        "--model",
        str(model),
        "--split",
        split,
        "--episodes",
        "10",
        "--out",
        str(out),
        "--device",
        "cuda",
        "--observation-mode",
        "paper",
        "--task-names",
        task_names,
        "--label",
        "Meta-SAC" if algo == "meta_sac" else "Pro",
    ]
    run(cmd, out)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for group, train_tasks, eval_split, eval_tasks in [
        ("group1", G1_TRAIN, "train", G1_TRAIN),
        ("group2", G2_TRAIN, "test", G2_TEST),
    ]:
        for algo in ["ppo", "ddpg", "td3", "sac"]:
            train_baseline(group, algo, train_tasks, eval_split, eval_tasks)
        for algo in ["adapter_meta_sac"]:
            train_meta(group, algo, train_tasks, eval_split, eval_tasks)
        for algo in ["ppo", "ddpg", "td3", "sac"]:
            evaluate_baseline(group, algo, eval_split, eval_tasks)
        for algo in ["adapter_meta_sac"]:
            evaluate_meta(group, algo, eval_split, eval_tasks)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(f"command failed with code {exc.returncode}: {' '.join(exc.cmd)}", file=sys.stderr)
        raise
