#!/usr/bin/env python3
"""Run the final paper-structured integrated experiment.

The suite intentionally uses one nominal evaluation setting:

* Simulation 1 / Group 1: PPO, DDPG, TD3, SAC, Pro on four Group-1 tasks.
* Simulation 2 / Group 2: same five algorithms, eight train tasks, four unseen
  test tasks.
* Simulation 3 / Ablation: Pro variants on the Group-2 unseen test setting.

The default environment follows the paper-facing setting requested for the
final report: paper reward, cascade attitude/thrust response, strict success
threshold, and a 2.5 m start height above the moving platform.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "bin" / "python"
OUT = ROOT / "artifacts" / "paper_integrated_final"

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


def run(cmd: list[str], target: Path, force: bool) -> None:
    if target.exists() and not force:
        print(f"[skip] {target}", flush=True)
        return
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def common_env_args(args: argparse.Namespace) -> list[str]:
    return [
        "--observation-mode",
        "extended",
        "--control-mode",
        "cascade",
        "--reward-mode",
        args.reward_mode,
        "--success-mode",
        args.success_mode,
        "--start-mode",
        "near_platform",
        "--start-offset",
        args.start_offset,
        "--task-speed-scale",
        str(args.task_speed_scale),
    ]


def baseline_extra(algo: str) -> list[str]:
    if algo == "ppo":
        return ["--ppo-ent-coef", "0.005", "--ppo-n-steps", "512", "--ppo-batch-size", "256", "--n-envs", "4"]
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
        *common_env_args(args),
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
        "paper_horizontal",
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
        "--bc-steps",
        str(args.baseline_bc_steps),
        "--bc-samples",
        str(args.baseline_bc_samples),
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
        "--reward-scale",
        str(args.direct_reward_scale),
        "--exploration",
        args.direct_exploration,
        "--prelearning-policy",
        args.direct_prelearning_policy,
        "--heuristic-prob",
        str(args.heuristic_prob),
        "--action-noise",
        str(args.direct_action_noise),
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
        *common_env_args(args),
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
    ]
    if args.bc_steps > 0:
        cmd.extend(["--bc-steps", str(args.bc_steps)])
    if args.bc_reg_weight > 0:
        cmd.extend(["--bc-reg-weight", str(args.bc_reg_weight)])
        cmd.extend(["--bc-reg-steps", str(args.bc_reg_steps)])
    if args.demo_replay_samples > 0:
        cmd.extend(["--demo-replay-samples", str(args.demo_replay_samples)])
    if args.direct_fixed_alpha:
        cmd.extend(["--fixed-alpha", "--alpha", str(args.direct_alpha)])
    cmd.extend(
        [
            "--actor-lr",
            str(args.direct_actor_lr),
            "--critic-lr",
            str(args.direct_critic_lr),
            "--encoder-lr",
            str(args.direct_encoder_lr),
            "--adapter-lr",
            str(args.direct_adapter_lr),
            "--post-bc-actor-lr",
            str(args.direct_post_bc_actor_lr),
            "--post-bc-encoder-lr",
            str(args.direct_post_bc_encoder_lr),
            "--post-bc-adapter-lr",
            str(args.direct_post_bc_adapter_lr),
        ]
    )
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
        *common_env_args(args),
        "--label",
        LABELS[algo],
        "--output-split-label",
        group,
    ]
    run(cmd, out, args.force)


def evaluate_direct(group: str, algo: str, model: Path, split: str, tasks: str, args: argparse.Namespace) -> None:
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
        *common_env_args(args),
        "--label",
        LABELS[algo],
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
        *common_env_args(args),
    ]
    run(cmd, gif, args.force)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group1-steps", type=int, default=135_000)
    parser.add_argument("--group2-steps", type=int, default=400_000)
    parser.add_argument("--ablation-steps", type=int, default=80_000)
    parser.add_argument("--eval-freq", type=int, default=500)
    parser.add_argument("--eval-episodes", type=int, default=1)
    parser.add_argument("--final-episodes", type=int, default=10)
    parser.add_argument("--reward-mode", choices=["paper", "paper_shaped", "shaped", "thesis", "touchdown"], default="paper")
    parser.add_argument(
        "--success-mode",
        choices=["strict", "precision", "landing_zone", "practical", "landing", "settled"],
        default="strict",
    )
    parser.add_argument("--start-offset", default="0.0,0.0,2.4")
    parser.add_argument("--task-speed-scale", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--direct-exploration", choices=["random", "heuristic", "mixed"], default="random")
    parser.add_argument("--direct-prelearning-policy", choices=["random", "policy", "heuristic"], default="random")
    parser.add_argument("--heuristic-prob", type=float, default=0.0)
    parser.add_argument("--direct-learning-starts", type=int, default=2_000)
    parser.add_argument("--direct-updates-per-step", type=int, default=1)
    parser.add_argument("--direct-update-every", type=int, default=4)
    parser.add_argument("--direct-reward-scale", type=float, default=1.0)
    parser.add_argument("--direct-action-noise", type=float, default=0.20)
    parser.add_argument("--direct-fixed-alpha", action="store_true")
    parser.add_argument("--direct-alpha", type=float, default=0.05)
    parser.add_argument("--direct-actor-lr", type=float, default=0.0002)
    parser.add_argument("--direct-critic-lr", type=float, default=0.0002)
    parser.add_argument("--direct-encoder-lr", type=float, default=0.0002)
    parser.add_argument("--direct-adapter-lr", type=float, default=0.0002)
    parser.add_argument("--direct-post-bc-actor-lr", type=float, default=-1.0)
    parser.add_argument("--direct-post-bc-encoder-lr", type=float, default=-1.0)
    parser.add_argument("--direct-post-bc-adapter-lr", type=float, default=-1.0)
    parser.add_argument("--baseline-bc-steps", type=int, default=0)
    parser.add_argument("--baseline-bc-samples", type=int, default=4096)
    parser.add_argument("--bc-steps", type=int, default=0)
    parser.add_argument("--bc-reg-weight", type=float, default=0.0)
    parser.add_argument("--bc-reg-steps", type=int, default=1)
    parser.add_argument("--demo-replay-samples", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--main-algos", default="ppo,ddpg,td3,sac,adapter_meta_sac")
    parser.add_argument("--ablation-algos", default="meta_sac,adapter_sac,sac,adapter_meta_sac")
    parser.add_argument("--skip-rollouts", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    main_algos = [item.strip() for item in args.main_algos.split(",") if item.strip()]
    ablation_algos = [item.strip() for item in args.ablation_algos.split(",") if item.strip()]

    models: dict[tuple[str, str], Path] = {}
    for group, steps, train_tasks, eval_split, eval_tasks, base_seed in [
        ("group1", args.group1_steps, G1_TASKS, "train", G1_TASKS, 41_000),
        ("group2", args.group2_steps, G2_TRAIN_TASKS, "test", G2_TEST_TASKS, 42_000),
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
            43_000 + index,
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
