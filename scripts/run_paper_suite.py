#!/usr/bin/env python3
"""Run the paper-aligned evaluation, figures, rollout GIFs, and HTML report."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["heuristic", "sac", "meta_sac", "adapter_meta_sac"], default="heuristic")
    parser.add_argument("--model", default="")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--out-dir", default="artifacts/paper_aligned")
    parser.add_argument("--record-split", choices=["none", "train", "test", "all"], default="test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--observation-mode", choices=["paper", "extended"], default="paper")
    args = parser.parse_args()

    python = sys.executable
    out_dir = Path(args.out_dir)
    results_dir = out_dir / "results"
    figures_dir = out_dir / "figures"
    videos_dir = out_dir / "videos"
    report_dir = out_dir / "report"

    run([python, "scripts/make_paper_figures.py", "--out-dir", str(figures_dir)])

    csv_files = []
    for split in ["train", "test"]:
        csv_path = results_dir / f"{args.algo}_{split}_eval.csv"
        cmd = [
            python,
            "scripts/evaluate_paper.py",
            "--algo",
            args.algo,
            "--split",
            split,
            "--episodes",
            str(args.episodes),
            "--out",
            str(csv_path),
            "--device",
            args.device,
            "--observation-mode",
            args.observation_mode,
        ]
        if args.algo != "heuristic":
            cmd.extend(["--model", args.model])
        run(cmd)
        csv_files.append(str(csv_path))

    task_names = {
        "train": [
            "train_line_slow",
            "train_line_fast",
            "train_sine_low",
            "train_sine_high",
            "train_arc_left",
            "train_arc_right",
            "train_zigzag_small",
            "train_zigzag_large",
        ],
        "test": ["test_line_mid", "test_sine_shifted", "test_arc_wide", "test_zigzag_unseen"],
    }
    record_splits = [] if args.record_split == "none" else ["train", "test"] if args.record_split == "all" else [args.record_split]
    video_files = []
    rollout_figures = []
    for split in record_splits:
        for task in task_names[split]:
            gif = videos_dir / f"{args.algo}_{task}.gif"
            traj_csv = figures_dir / f"{args.algo}_{task}_rollout.csv"
            traj_png = figures_dir / f"{args.algo}_{task}_rollout_3d.png"
            cmd = [
                python,
                "scripts/record_paper_rollout.py",
                "--algo",
                args.algo,
                "--task",
                task,
                "--out",
                str(gif),
                "--trajectory-csv",
                str(traj_csv),
                "--trajectory-plot",
                str(traj_png),
                "--device",
                args.device,
                "--observation-mode",
                args.observation_mode,
            ]
            if args.algo != "heuristic":
                cmd.extend(["--model", args.model])
            run(cmd)
            video_files.append(str(gif))
            rollout_figures.append(str(traj_png))

    paper_figures = [
        str(figures_dir / "train_platform_trajectories_3d.png"),
        str(figures_dir / "test_platform_trajectories_3d.png"),
    ]
    run(
        [
            python,
            "scripts/make_paper_report.py",
            *csv_files,
            "--videos",
            *video_files,
            "--figures",
            *paper_figures,
            *rollout_figures,
            "--out-dir",
            str(report_dir),
        ]
    )
    print(f"report={report_dir / 'index.html'}")


if __name__ == "__main__":
    main()
