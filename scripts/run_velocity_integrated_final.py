#!/usr/bin/env python3
"""Run the final velocity-action pure-RL benchmark.

This keeps the paper-facing experiment structure:

* Simulation 1 / Group 1: PPO, DDPG, TD3, SAC, PRO on four known tasks.
* Simulation 2 / Group 2: the same algorithms on eight train tasks and four
  unseen test tasks.
* Simulation 3 / Ablation: PRO variants on the Group-2 unseen setting.

The important departure from the paper reproduction is the action interface:
the policy outputs high-level velocity commands [vx, vy, vz, yaw_rate] instead
of low-level [pitch, roll, yaw_rate, thrust]. No heuristic warm-start, behavior
cloning, residual controller, or demo replay is used.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "bin" / "python"
OUT = ROOT / "artifacts" / "velocity_integrated_final"

G1_TASKS = "train_line_slow,train_line_fast,train_sine_low,train_sine_high"
G2_TRAIN_TASKS = (
    "train_line_slow,train_line_fast,train_sine_low,train_sine_high,"
    "train_arc_left,train_arc_right,train_zigzag_small,train_zigzag_large"
)
G2_TEST_TASKS = "test_line_mid,test_sine_shifted,test_arc_wide,test_zigzag_unseen"
ALL_PRO_TRAJECTORY_TASKS = [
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

MAIN_ALGOS = ["ppo", "ddpg", "td3", "sac", "adapter_meta_sac"]
ABLATION_ALGOS = ["meta_sac", "adapter_sac", "sac", "adapter_meta_sac"]
LABELS = {
    "ppo": "PPO",
    "ddpg": "DDPG",
    "td3": "TD3",
    "sac": "SAC",
    "meta_sac": "PRO w/o adapter network",
    "adapter_sac": "PRO w/o latent encoder",
    "adapter_meta_sac": "PRO",
}
ABLATION_LABELS = {
    "meta_sac": "PRO w/o adapter network",
    "adapter_sac": "PRO w/o latent encoder",
    "sac": "PRO w/o latent encoder and adapter network",
    "adapter_meta_sac": "PRO",
}


def run(cmd: list[str], target: Path, force: bool) -> None:
    if target.exists() and not force:
        print(f"[skip] {target}", flush=True)
        return
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def train_env_args(args: argparse.Namespace) -> list[str]:
    return [
        "--observation-mode",
        "extended",
        "--control-mode",
        "velocity",
        "--reward-mode",
        args.reward_mode,
        "--success-mode",
        args.train_success_mode,
        "--start-mode",
        "near_platform",
        "--start-offset",
        args.start_offset,
        "--task-speed-scale",
        str(args.task_speed_scale),
    ]


def eval_env_args(args: argparse.Namespace) -> list[str]:
    return [
        "--observation-mode",
        "extended",
        "--control-mode",
        "velocity",
        "--reward-mode",
        args.reward_mode,
        "--success-mode",
        args.eval_success_mode,
        "--start-mode",
        "near_platform",
        "--start-offset",
        args.start_offset,
        "--task-speed-scale",
        str(args.task_speed_scale),
    ]


def baseline_extra(algo: str) -> list[str]:
    if algo == "ppo":
        return ["--ppo-ent-coef", "0.01", "--ppo-n-steps", "512", "--ppo-batch-size", "256", "--n-envs", "4"]
    if algo == "ddpg":
        return ["--learning-starts", "1000", "--train-freq", "8", "--gradient-steps", "1", "--action-noise", "0.18", "--n-envs", "2"]
    if algo == "td3":
        return ["--learning-starts", "1000", "--train-freq", "8", "--gradient-steps", "1", "--action-noise", "0.18", "--n-envs", "2"]
    if algo == "sac":
        return ["--learning-starts", "1000", "--train-freq", "8", "--gradient-steps", "1", "--n-envs", "2", "--sac-ent-coef", "auto_0.05"]
    raise ValueError(algo)


def train_baseline(
    group: str,
    algo: str,
    steps: int,
    train_tasks: str,
    eval_split: str,
    eval_tasks: str,
    seed: int,
    args: argparse.Namespace,
) -> Path:
    group_dir = OUT / group
    best_base = group_dir / "models" / f"{algo}_best"
    best_zip = best_base.with_suffix(".zip")
    device = "cpu" if algo == "ppo" else args.device
    cmd = [
        str(PY),
        "scripts/train_baseline.py",
        "--algo",
        algo,
        "--timesteps",
        str(steps),
        "--seed",
        str(seed),
        "--device",
        device,
        "--env",
        "paper",
        *train_env_args(args),
        "--eval-success-mode",
        args.eval_success_mode,
        "--train-task-names",
        train_tasks,
        "--eval-freq",
        str(args.eval_freq),
        "--eval-split",
        eval_split,
        "--eval-task-names",
        eval_tasks,
        "--eval-episodes",
        str(args.eval_episodes),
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
        str(args.learning_rate),
        "--batch-size",
        "256",
        *baseline_extra(algo),
    ]
    run(cmd, best_zip, args.force)
    return best_zip


def train_direct(
    group: str,
    algo: str,
    steps: int,
    train_tasks: str,
    eval_split: str,
    eval_tasks: str,
    seed: int,
    args: argparse.Namespace,
) -> Path:
    group_dir = OUT / group
    best_model = group_dir / "models" / f"{algo}_best.pt"
    cmd = [
        str(PY),
        "scripts/train_paper.py",
        "--algo",
        algo,
        "--timesteps",
        str(steps),
        "--learning-starts",
        str(args.direct_learning_starts),
        "--updates-per-step",
        str(args.direct_updates_per_step),
        "--update-every",
        str(args.direct_update_every),
        "--exploration",
        "random",
        "--heuristic-prob",
        "0.0",
        "--seed",
        str(seed),
        "--device",
        args.device,
        "--out-dir",
        str(group_dir / "models"),
        "--log",
        str(group_dir / "logs" / f"{algo}_train.csv"),
        "--manifest",
        str(group_dir / "manifests" / f"{algo}_manifest.json"),
        *train_env_args(args),
        "--eval-success-mode",
        args.eval_success_mode,
        "--train-task-names",
        train_tasks,
        "--eval-freq",
        str(args.eval_freq),
        "--eval-split",
        eval_split,
        "--eval-task-names",
        eval_tasks,
        "--eval-episodes",
        str(args.eval_episodes),
        "--eval-log",
        str(group_dir / "logs" / f"{algo}_eval.csv"),
        "--best-model",
        str(best_model),
        "--actor-lr",
        str(args.direct_actor_lr),
        "--critic-lr",
        str(args.direct_critic_lr),
        "--encoder-lr",
        str(args.direct_encoder_lr),
        "--adapter-lr",
        str(args.direct_adapter_lr),
    ]
    run(cmd, best_model, args.force)
    return best_model


def evaluate_baseline(group: str, algo: str, model: Path, split: str, tasks: str, args: argparse.Namespace) -> None:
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
        str(args.final_episodes),
        "--out",
        str(out),
        "--device",
        args.device,
        "--env",
        "paper",
        *eval_env_args(args),
        "--label",
        LABELS[algo],
        "--output-split-label",
        group,
    ]
    run(cmd, out, args.force)


def evaluate_direct(group: str, algo: str, model: Path, split: str, tasks: str, args: argparse.Namespace) -> None:
    label = ABLATION_LABELS[algo] if group == "ablation" else LABELS[algo]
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
        str(args.final_episodes),
        "--out",
        str(out),
        "--device",
        args.device,
        *eval_env_args(args),
        "--label",
        label,
    ]
    run(cmd, out, args.force)


def record_pro(group: str, model: Path, task: str, args: argparse.Namespace) -> None:
    base = OUT / "rollouts" / f"pro_{group}_{task}"
    gif = OUT / "videos" / f"pro_{group}_{task}.gif"
    cmd = [
        str(PY),
        "scripts/record_paper_rollout.py",
        "--algo",
        "adapter_meta_sac",
        "--model",
        str(model),
        "--task",
        task,
        "--out",
        str(gif),
        "--device",
        args.device,
        "--frame-skip",
        "3",
        "--trajectory-csv",
        str(base.with_suffix(".csv")),
        "--trajectory-plot",
        str(base.with_suffix(".png")),
        *eval_env_args(args),
    ]
    run(cmd, gif, args.force)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group1-steps", type=int, default=60_000)
    parser.add_argument("--group2-steps", type=int, default=120_000)
    parser.add_argument("--ablation-steps", type=int, default=60_000)
    parser.add_argument("--eval-freq", type=int, default=2_000)
    parser.add_argument("--eval-episodes", type=int, default=1)
    parser.add_argument("--final-episodes", type=int, default=5)
    parser.add_argument("--reward-mode", choices=["paper", "paper_shaped", "shaped", "thesis", "touchdown"], default="touchdown")
    parser.add_argument("--train-success-mode", choices=["strict", "precision", "landing_zone", "practical", "landing", "settled"], default="settled")
    parser.add_argument("--eval-success-mode", choices=["strict", "precision", "landing_zone", "practical", "landing", "settled"], default="landing")
    parser.add_argument("--start-offset", default="0.0,0.0,2.4")
    parser.add_argument("--task-speed-scale", type=float, default=1.60)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--direct-learning-starts", type=int, default=1_000)
    parser.add_argument("--direct-updates-per-step", type=int, default=1)
    parser.add_argument("--direct-update-every", type=int, default=2)
    parser.add_argument("--direct-actor-lr", type=float, default=0.0003)
    parser.add_argument("--direct-critic-lr", type=float, default=0.0003)
    parser.add_argument("--direct-encoder-lr", type=float, default=0.0003)
    parser.add_argument("--direct-adapter-lr", type=float, default=0.0003)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--main-algos", default="ppo,ddpg,td3,sac,adapter_meta_sac")
    parser.add_argument("--ablation-algos", default="meta_sac,adapter_sac,sac,adapter_meta_sac")
    parser.add_argument("--skip-rollouts", action="store_true")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.clean and OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)

    main_algos = [item.strip() for item in args.main_algos.split(",") if item.strip()]
    ablation_algos = [item.strip() for item in args.ablation_algos.split(",") if item.strip()]

    models: dict[tuple[str, str], Path] = {}
    for group, steps, train_tasks, eval_split, eval_tasks, base_seed in [
        ("group1", args.group1_steps, G1_TASKS, "train", G1_TASKS, 61_000),
        ("group2", args.group2_steps, G2_TRAIN_TASKS, "test", G2_TEST_TASKS, 62_000),
    ]:
        for index, algo in enumerate(main_algos):
            if algo in {"ppo", "ddpg", "td3", "sac"}:
                model = train_baseline(group, algo, steps, train_tasks, eval_split, eval_tasks, base_seed + index, args)
                evaluate_baseline(group, algo, model, eval_split, eval_tasks, args)
            else:
                model = train_direct(group, algo, steps, train_tasks, eval_split, eval_tasks, base_seed + index, args)
                evaluate_direct(group, algo, model, eval_split, eval_tasks, args)
            models[(group, algo)] = model

    for index, algo in enumerate(ablation_algos):
        model = train_direct(
            "ablation",
            algo,
            args.ablation_steps,
            G2_TRAIN_TASKS,
            "test",
            G2_TEST_TASKS,
            63_000 + index,
            args,
        )
        evaluate_direct("ablation", algo, model, "test", G2_TEST_TASKS, args)
        models[("ablation", algo)] = model

    if not args.skip_rollouts:
        pro_model = models.get(("group2", "adapter_meta_sac")) or models.get(("group1", "adapter_meta_sac"))
        if pro_model is not None:
            for task in ALL_PRO_TRAJECTORY_TASKS:
                record_pro("all", pro_model, task, args)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(f"command failed with code {exc.returncode}: {' '.join(exc.cmd)}", file=sys.stderr)
        raise
