#!/usr/bin/env python3
"""Summarize landing evaluation CSV files."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_files", nargs="+")
    parser.add_argument("--out", default="results/summary.csv")
    args = parser.parse_args()

    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for csv_file in args.csv_files:
        with Path(csv_file).open(newline="") as f:
            for row in csv.DictReader(f):
                groups[(row["algo"], row["split"])].append(row)

    rows = []
    for (algo, split), items in sorted(groups.items()):
        n = len(items)
        success_rate = sum(int(item["success"]) for item in items) / n
        collision_rate = sum(int(item["collision"]) for item in items) / n
        mean_steps = sum(int(item["steps"]) for item in items) / n
        mean_distance = sum(float(item["distance"]) for item in items) / n
        mean_horizontal = sum(float(item["horizontal_distance"]) for item in items) / n
        mean_vertical = sum(float(item["vertical_distance"]) for item in items) / n
        mean_return = sum(float(item["return"]) for item in items) / n
        rows.append(
            {
                "algo": algo,
                "split": split,
                "episodes": n,
                "success_rate": f"{success_rate:.3f}",
                "collision_rate": f"{collision_rate:.3f}",
                "mean_steps": f"{mean_steps:.1f}",
                "mean_distance": f"{mean_distance:.3f}",
                "mean_horizontal_distance": f"{mean_horizontal:.3f}",
                "mean_vertical_distance": f"{mean_vertical:.3f}",
                "mean_return": f"{mean_return:.1f}",
            }
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"saved={out}")
    for row in rows:
        print(
            f"{row['algo']:10s} split={row['split']} "
            f"success={row['success_rate']} "
            f"distance={row['mean_distance']} "
            f"return={row['mean_return']}"
        )


if __name__ == "__main__":
    main()

