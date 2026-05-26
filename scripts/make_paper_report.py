#!/usr/bin/env python3
"""Create graphs and an HTML report for paper-style experiments."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def load_rows(paths: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in paths:
        with Path(path).open(newline="") as f:
            rows.extend(csv.DictReader(f))
    return rows


def summarize(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[(row["algo"], row["split"])].append(row)

    summary = []
    for (algo, split), items in sorted(groups.items()):
        n = len(items)
        summary.append(
            {
                "algo": algo,
                "split": split,
                "episodes": str(n),
                "success_rate": f"{sum(int(x['success']) for x in items) / n:.3f}",
                "collision_rate": f"{sum(int(x['collision']) for x in items) / n:.3f}",
                "mean_steps": f"{sum(int(x['steps']) for x in items) / n:.1f}",
                "mean_distance": f"{sum(float(x['distance']) for x in items) / n:.3f}",
                "mean_return": f"{sum(float(x['return']) for x in items) / n:.1f}",
            }
        )
    return summary


def write_csv(rows: list[dict[str, str]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_chart(summary: list[dict[str, str]], out: Path) -> None:
    algos = sorted({row["algo"] for row in summary})
    splits = ["train", "test"]
    values = {(row["algo"], row["split"]): float(row["success_rate"]) for row in summary}
    x = range(len(algos))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for idx, split in enumerate(splits):
        offset = (idx - 0.5) * width
        ax.bar([i + offset for i in x], [values.get((algo, split), 0.0) for algo in algos], width, label=split)
    ax.set_xticks(list(x), algos)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Landing success rate")
    ax.set_title("Paper-Style Landing Experiment")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def write_html(summary: list[dict[str, str]], chart: Path, videos: list[str], figures: list[str], out: Path) -> None:
    table_rows = "\n".join(
        "<tr>"
        + "".join(
            f"<td>{row[key]}</td>"
            for key in ["algo", "split", "episodes", "success_rate", "collision_rate", "mean_steps", "mean_distance", "mean_return"]
        )
        + "</tr>"
        for row in summary
    )
    video_tags = "\n".join(
        f'<div><img src="{Path(video).resolve().as_uri()}" alt="{Path(video).name}"><p>{Path(video).name}</p></div>'
        for video in videos
    )
    figure_tags = "\n".join(
        f'<div><img src="{Path(figure).resolve().as_uri()}" alt="{Path(figure).name}"><p>{Path(figure).name}</p></div>'
        for figure in figures
    )
    html = f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Paper-Style Landing Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 0; background: #f5f6f8; color: #1f2933; }}
    main {{ max-width: 1100px; margin: 0 auto; padding: 28px 20px 48px; }}
    section {{ margin-top: 24px; background: white; border: 1px solid #d7dce2; border-radius: 8px; padding: 18px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid #e3e7eb; text-align: right; }}
    th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
    th {{ background: #eef2f6; }}
    img {{ max-width: 100%; border: 1px solid #d7dce2; border-radius: 6px; }}
    .videos {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }}
  </style>
</head>
<body>
<main>
  <h1>Paper-Style Quadrotor Landing Report</h1>
  <p>Direct PyTorch implementation: SAC, Meta-SAC, Adapter-Meta-SAC-ready environment and reporting.</p>
  <section>
    <h2>Summary</h2>
    <table>
      <thead><tr><th>Algo</th><th>Split</th><th>Episodes</th><th>Success</th><th>Collision</th><th>Mean Steps</th><th>Mean Distance</th><th>Mean Return</th></tr></thead>
      <tbody>{table_rows}</tbody>
    </table>
  </section>
  <section>
    <h2>Success Rate</h2>
    <img src="{chart.resolve().as_uri()}" alt="success rate chart">
  </section>
  <section>
    <h2>Task And Rollout Trajectories</h2>
    <div class="videos">{figure_tags}</div>
  </section>
  <section>
    <h2>Rollout Videos</h2>
    <div class="videos">{video_tags}</div>
  </section>
</main>
</body>
</html>
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_files", nargs="+")
    parser.add_argument("--out-dir", default="artifacts/paper_report")
    parser.add_argument("--videos", nargs="*", default=[])
    parser.add_argument("--figures", nargs="*", default=[])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    rows = load_rows(args.csv_files)
    summary = summarize(rows)
    summary_csv = out_dir / "summary.csv"
    chart = out_dir / "success_rate.png"
    html = out_dir / "index.html"
    write_csv(summary, summary_csv)
    write_chart(summary, chart)
    write_html(summary, chart, args.videos, args.figures, html)
    print(f"summary={summary_csv}")
    print(f"chart={chart}")
    print(f"html={html}")


if __name__ == "__main__":
    main()
