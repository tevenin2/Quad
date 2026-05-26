#!/usr/bin/env python3
"""Run the final paper-aligned MuJoCo reproduction suite.

The final suite keeps one experimental story:

* Group 1: four seen platform trajectories.
* Group 2: eight training trajectories and four unseen test trajectories.
* Ablation: SAC, Meta-SAC, Adapter-SAC, Adapter-Meta-SAC on the same fixed
  environment.

All runs use the same cascaded low-level attitude/thrust model, the same high
start above the moving platform, the same landing-board success criterion, and
the same dense evaluation protocol.
"""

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
ALL_TRAJECTORY_TASKS = [
    "train_line_slow",
    "train_line_fast",
    "train_sine_low",
    "train_sine_high",
    "train_arc_left",
    "train_arc_right",
    "train_zigzag_small",
    "train_zigzag_large",
    "test_line_mid",
    "test_sine_shifted",
    "test_arc_wide",
    "test_zigzag_unseen",
]


ALGO_LABELS = {
    "sac": "SAC",
    "meta_sac": "Meta-SAC",
    "adapter_sac": "Adapter-SAC",
    "adapter_meta_sac": "Adapter-Meta-SAC",
}


def run(cmd: list[str], target: Path, force: bool = False) -> None:
    if target.exists() and not force:
        print(f"[skip] {target}", flush=True)
        return
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def train(
    group: str,
    algo: str,
    timesteps: int,
    train_tasks: str,
    eval_split: str,
    eval_tasks: str,
    eval_freq: int,
    seed: int,
    force: bool,
) -> Path:
    group_dir = OUT / group
    best_model = group_dir / "models" / f"{algo}_best.pt"
    cmd = [
        str(PY),
        "scripts/train_paper.py",
        "--algo",
        algo,
        "--timesteps",
        str(timesteps),
        "--learning-starts",
        "1000",
        "--updates-per-step",
        "1",
        "--update-every",
        "16",
        "--reward-scale",
        "0.01",
        "--exploration",
        "mixed",
        "--heuristic-prob",
        "0.55",
        "--action-noise",
        "0.015",
        "--bc-steps",
        "6000",
        "--bc-reg-weight",
        "50.0",
        "--fixed-alpha",
        "--alpha",
        "0.01",
        "--seed",
        str(seed),
        "--device",
        "cuda",
        "--out-dir",
        str(group_dir / "models"),
        "--log",
        str(group_dir / "logs" / f"{algo}_train.csv"),
        "--manifest",
        str(group_dir / "manifests" / f"{algo}_manifest.json"),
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
        "--eval-log",
        str(group_dir / "logs" / f"{algo}_eval.csv"),
        "--best-model",
        str(best_model),
    ]
    run(cmd, best_model, force)
    return best_model


def evaluate(group: str, algo: str, model: Path, split: str, tasks: str, force: bool) -> None:
    out = OUT / group / "evaluations" / f"{algo}_{split}.csv"
    cmd = [
        str(PY),
        "scripts/evaluate_paper.py",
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
        ALGO_LABELS[algo],
    ]
    run(cmd, out, force)


def record_rollout(group: str, algo: str, model: Path, task: str, force: bool) -> None:
    base = OUT / "rollouts" / f"{group}_{algo}_{task}"
    gif = OUT / "videos" / f"{group}_{algo}_{task}.gif"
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
        str(base.with_suffix(".csv")),
        "--trajectory-plot",
        str(base.with_suffix(".png")),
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
    ]
    run(cmd, gif, force)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group1-steps", type=int, default=135_000)
    parser.add_argument("--group2-steps", type=int, default=400_000)
    parser.add_argument("--ablation-steps", type=int, default=80_000)
    parser.add_argument("--eval-freq-g1", type=int, default=2_500)
    parser.add_argument("--eval-freq-g2", type=int, default=5_000)
    parser.add_argument("--main-algos", default="sac,meta_sac")
    parser.add_argument("--ablation-algos", default="sac,meta_sac,adapter_sac,adapter_meta_sac")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    main_algos = [item.strip() for item in args.main_algos.split(",") if item.strip()]
    ablation_algos = [item.strip() for item in args.ablation_algos.split(",") if item.strip()]

    models: dict[tuple[str, str], Path] = {}
    for index, algo in enumerate(main_algos):
        model = train(
            "group1",
            algo,
            args.group1_steps,
            G1_TASKS,
            "train",
            G1_TASKS,
            args.eval_freq_g1,
            11_000 + index,
            args.force,
        )
        models[("group1", algo)] = model
        evaluate("group1", algo, model, "train", G1_TASKS, args.force)

    for index, algo in enumerate(main_algos):
        model = train(
            "group2",
            algo,
            args.group2_steps,
            G2_TRAIN_TASKS,
            "test",
            G2_TEST_TASKS,
            args.eval_freq_g2,
            12_000 + index,
            args.force,
        )
        models[("group2", algo)] = model
        evaluate("group2", algo, model, "test", G2_TEST_TASKS, args.force)

    for index, algo in enumerate(ablation_algos):
        model = train(
            "ablation",
            algo,
            args.ablation_steps,
            G2_TRAIN_TASKS,
            "test",
            G2_TEST_TASKS,
            args.eval_freq_g1,
            13_000 + index,
            args.force,
        )
        models[("ablation", algo)] = model
        evaluate("ablation", algo, model, "test", G2_TEST_TASKS, args.force)

    trajectory_algo = "meta_sac" if ("group2", "meta_sac") in models else main_algos[-1]
    trajectory_model = models.get(("group2", trajectory_algo))
    if trajectory_model is not None:
        for task in ALL_TRAJECTORY_TASKS:
            record_rollout("group2", trajectory_algo, trajectory_model, task, args.force)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(f"command failed with code {exc.returncode}: {' '.join(exc.cmd)}", file=sys.stderr)
        raise
