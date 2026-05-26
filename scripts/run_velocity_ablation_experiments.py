#!/usr/bin/env python3
"""Run a learnable velocity-action ablation benchmark.

This is intentionally separate from the exact paper reproduction. It keeps
the paper's Group-1 task structure but uses a common high-level velocity
action and pad-zone landing criterion so the environment can produce useful
success-rate differences for a capstone-level ablation analysis.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "bin" / "python"
OUT = ROOT / "artifacts" / "velocity_ablation_final"
GROUP1_TASKS = "train_line_slow,train_line_fast,train_sine_low,train_sine_high"

ABLATIONS = [
    ("sac", "No latent + no adapter"),
    ("adapter_sac", "No latent encoder"),
    ("meta_sac", "No adapter network"),
    ("adapter_meta_sac", "Pro full"),
]


def run(cmd: list[str], target: Path) -> None:
    if target.exists():
        print(f"[skip] {target}", flush=True)
        return
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def train(algo: str, label: str) -> None:
    model_path = OUT / "models" / f"{algo}_best.pt"
    cmd = [
        str(PY),
        "scripts/train_paper.py",
        "--algo",
        algo,
        "--timesteps",
        "50000",
        "--learning-starts",
        "1000",
        "--updates-per-step",
        "1",
        "--update-every",
        "2",
        "--exploration",
        "random",
        "--seed",
        "2026",
        "--device",
        "cuda",
        "--out-dir",
        str(OUT / "models"),
        "--log",
        str(OUT / "logs" / f"{algo}_train.csv"),
        "--manifest",
        str(OUT / "manifests" / f"{algo}_manifest.json"),
        "--observation-mode",
        "extended",
        "--control-mode",
        "velocity",
        "--reward-mode",
        "touchdown",
        "--success-mode",
        "landing_zone",
        "--task-speed-scale",
        "0.75",
        "--train-task-names",
        GROUP1_TASKS,
        "--eval-freq",
        "5000",
        "--eval-split",
        "train",
        "--eval-task-names",
        GROUP1_TASKS,
        "--eval-episodes",
        "3",
        "--eval-log",
        str(OUT / "logs" / f"{algo}_eval.csv"),
        "--best-model",
        str(model_path),
    ]
    run(cmd, model_path)


def evaluate(algo: str, label: str) -> None:
    out = OUT / "evaluations" / f"{algo}_landing_zone.csv"
    model = OUT / "models" / f"{algo}_best.pt"
    cmd = [
        str(PY),
        "scripts/evaluate_paper.py",
        "--algo",
        algo,
        "--model",
        str(model),
        "--split",
        "train",
        "--task-names",
        GROUP1_TASKS,
        "--episodes",
        "10",
        "--out",
        str(out),
        "--device",
        "cuda",
        "--observation-mode",
        "extended",
        "--control-mode",
        "velocity",
        "--reward-mode",
        "touchdown",
        "--success-mode",
        "landing_zone",
        "--task-speed-scale",
        "0.75",
        "--label",
        label,
    ]
    run(cmd, out)


def record(algo: str, label: str, task: str) -> None:
    safe = algo.replace("_", "-")
    gif = OUT / "videos" / f"{safe}_{task}.gif"
    model = OUT / "models" / f"{algo}_best.pt"
    cmd = [
        str(PY),
        "scripts/record_paper_rollout.py",
        "--algo",
        algo,
        "--model",
        str(model),
        "--task",
        task,
        "--out",
        str(gif),
        "--device",
        "cuda",
        "--frame-skip",
        "3",
        "--trajectory-csv",
        str(OUT / "rollouts" / f"{safe}_{task}.csv"),
        "--trajectory-plot",
        str(OUT / "rollouts" / f"{safe}_{task}_3d.png"),
        "--observation-mode",
        "extended",
        "--control-mode",
        "velocity",
        "--reward-mode",
        "touchdown",
        "--success-mode",
        "landing_zone",
        "--task-speed-scale",
        "0.75",
    ]
    run(cmd, gif)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for algo, label in ABLATIONS:
        train(algo, label)
        evaluate(algo, label)
    # Record the full Pro and SAC baseline on representative tasks. The final
    # dashboard will mark whether each rollout was successful from its CSV.
    record("adapter_meta_sac", "Pro full", "train_line_fast")
    record("sac", "No latent + no adapter", "train_sine_low")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(f"command failed with code {exc.returncode}: {' '.join(exc.cmd)}", file=sys.stderr)
        raise
