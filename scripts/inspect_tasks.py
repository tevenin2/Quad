#!/usr/bin/env python3
"""Print the paper-style train/test trajectory tasks."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meta_landing.trajectories import summarize_tasks, tasks_by_split


def main() -> None:
    for split in ("train", "test"):
        print(f"\n{split.upper()} TASKS")
        for item in summarize_tasks(tasks_by_split(split)):
            start = tuple(round(v, 3) for v in item["start"])
            end = tuple(round(v, 3) for v in item["end"])
            print(
                f"- {item['name']:20s} "
                f"family={item['family']:6s} "
                f"start={start} end={end} "
                f"duration={item['duration']}s"
            )


if __name__ == "__main__":
    main()

