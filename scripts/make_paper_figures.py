#!/usr/bin/env python3
"""Generate paper-style 3D trajectory figures for train/test platform tasks."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt

from meta_landing.paper_config import PAPER_PARAMS
from meta_landing.trajectories import PlatformTask, tasks_by_split


def sample_rows(task: PlatformTask, hz: float) -> list[dict[str, float | str | int]]:
    rows: list[dict[str, float | str | int]] = []
    for step, (t, position, velocity) in enumerate(task.sample(hz)):
        rows.append(
            {
                "split": task.split,
                "task": task.name,
                "family": task.family,
                "paper_group": task.paper_group,
                "step": step,
                "time": t,
                "x": position[0],
                "y": position[1],
                "z": position[2],
                "vx": velocity[0],
                "vy": velocity[1],
                "vz": velocity[2],
            }
        )
    return rows


def write_csv(rows: list[dict[str, float | str | int]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_tasks(tasks: list[PlatformTask], out: Path, title: str, hz: float) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(8.5, 6.2))
    ax = fig.add_subplot(111, projection="3d")
    half_x = PAPER_PARAMS.workspace_size[0] / 2.0
    half_y = PAPER_PARAMS.workspace_size[1] / 2.0
    for task in tasks:
        samples = task.sample(hz)
        xs = [position[0] for _, position, _ in samples]
        ys = [position[1] for _, position, _ in samples]
        zs = [position[2] for _, position, _ in samples]
        ax.plot(xs, ys, zs, linewidth=2.0, label=task.name)
        ax.scatter(xs[0], ys[0], zs[0], marker="o", s=18)
        ax.scatter(xs[-1], ys[-1], zs[-1], marker="x", s=28)
    ax.set_xlim(-half_x, half_x)
    ax.set_ylim(-half_y, half_y)
    ax.set_zlim(0.0, PAPER_PARAMS.workspace_size[2])
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="artifacts/paper_figures")
    parser.add_argument("--hz", type=float, default=PAPER_PARAMS.evaluation_frequency_hz)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    for split, title in [
        ("train", "Training Tasks: 8 Mobile Platform Trajectories"),
        ("test", "Testing Tasks: 4 Unseen Mobile Platform Trajectories"),
    ]:
        tasks = tasks_by_split(split)  # type: ignore[arg-type]
        rows = [row for task in tasks for row in sample_rows(task, args.hz)]
        write_csv(rows, out_dir / f"{split}_platform_trajectories.csv")
        plot_tasks(tasks, out_dir / f"{split}_platform_trajectories_3d.png", title, args.hz)
        print(f"{split}_csv={out_dir / f'{split}_platform_trajectories.csv'}")
        print(f"{split}_figure={out_dir / f'{split}_platform_trajectories_3d.png'}")


if __name__ == "__main__":
    main()
