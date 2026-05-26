#!/usr/bin/env python3
"""Build a human-readable final package from evaluation CSVs and artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import pandas as pd


def read_eval_csvs(paths: list[str]) -> pd.DataFrame:
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        frame["source_file"] = str(path)
        frames.append(frame)
    if not frames:
        raise SystemExit("At least one evaluation CSV is required")
    data = pd.concat(frames, ignore_index=True)
    numeric_cols = [
        "episode",
        "steps",
        "success",
        "collision",
        "distance",
        "horizontal_distance",
        "vertical_distance",
        "return",
    ]
    for col in numeric_cols:
        if col in data:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    return data


def summarize(data: pd.DataFrame) -> pd.DataFrame:
    grouped = data.groupby(["algo", "split"], as_index=False).agg(
        episodes=("success", "size"),
        success_rate=("success", "mean"),
        collision_rate=("collision", "mean"),
        mean_steps=("steps", "mean"),
        mean_distance=("distance", "mean"),
        mean_horizontal_distance=("horizontal_distance", "mean"),
        mean_vertical_distance=("vertical_distance", "mean"),
        mean_return=("return", "mean"),
    )
    return grouped.sort_values(["split", "success_rate", "mean_return"], ascending=[True, False, False])


def summarize_by_task(data: pd.DataFrame) -> pd.DataFrame:
    grouped = data.groupby(["algo", "split", "task"], as_index=False).agg(
        episodes=("success", "size"),
        success_rate=("success", "mean"),
        collision_rate=("collision", "mean"),
        mean_steps=("steps", "mean"),
        mean_distance=("distance", "mean"),
        mean_return=("return", "mean"),
    )
    return grouped.sort_values(["split", "algo", "task"])


def load_train_logs(paths: list[str]) -> pd.DataFrame:
    frames = []
    for path in paths:
        p = Path(path)
        if not p.exists() or p.stat().st_size == 0:
            continue
        frame = pd.read_csv(p)
        frame["source_file"] = str(path)
        if "algo" not in frame:
            frame["algo"] = p.stem.replace("_train", "")
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    data = pd.concat(frames, ignore_index=True)
    for col in ["step", "episode", "episode_steps", "episode_return", "success", "distance"]:
        if col in data:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    return data


def write_success_chart(summary: pd.DataFrame, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    algos = list(summary["algo"].drop_duplicates())
    splits = ["train", "test"]
    values = {
        (row.algo, row.split): float(row.success_rate)
        for row in summary.itertuples(index=False)
    }
    x = range(len(algos))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for idx, split in enumerate(splits):
        offset = (idx - 0.5) * width
        ax.bar([i + offset for i in x], [values.get((algo, split), 0.0) for algo in algos], width, label=split)
    ax.set_xticks(list(x), algos, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Landing success rate")
    ax.set_title("Paper-Aligned Landing Success")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def write_metric_chart(summary: pd.DataFrame, metric: str, title: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    test = summary[summary["split"] == "test"].copy()
    test = test.sort_values(metric, ascending=metric != "mean_return")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(test["algo"], test[metric])
    ax.set_title(title)
    ax.set_ylabel(metric.replace("_", " "))
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def write_training_curve(logs: pd.DataFrame, out: Path) -> None:
    if logs.empty or "episode_return" not in logs:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for algo, frame in logs.groupby("algo"):
        if "step" not in frame:
            continue
        smooth = frame.sort_values("step")["episode_return"].rolling(10, min_periods=1).mean()
        ax.plot(frame.sort_values("step")["step"], smooth, label=str(algo))
    ax.set_title("Training Return Curve")
    ax.set_xlabel("environment steps")
    ax.set_ylabel("episode return, rolling mean")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def copy_assets(paths: list[str], dest: Path) -> list[Path]:
    copied = []
    dest.mkdir(parents=True, exist_ok=True)
    for path in paths:
        source = Path(path)
        if not source.exists():
            continue
        target = dest / source.name
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)
        copied.append(target)
    return copied


def write_excel(
    out: Path,
    summary: pd.DataFrame,
    by_task: pd.DataFrame,
    raw: pd.DataFrame,
    logs: pd.DataFrame,
    manifest_rows: pd.DataFrame,
) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        by_task.to_excel(writer, sheet_name="by_task", index=False)
        raw.to_excel(writer, sheet_name="raw_eval", index=False)
        if not logs.empty:
            logs.to_excel(writer, sheet_name="train_logs", index=False)
        if not manifest_rows.empty:
            manifest_rows.to_excel(writer, sheet_name="manifests", index=False)


def load_manifests(paths: list[str]) -> pd.DataFrame:
    rows = []
    for path in paths:
        p = Path(path)
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        args = data.get("command_args", {})
        env = data.get("environment", {})
        algo = data.get("algorithm", {})
        rows.append(
            {
                "file": str(p),
                "created_at": data.get("created_at"),
                "elapsed_seconds": data.get("elapsed_seconds"),
                "algo": args.get("algo") or algo.get("name"),
                "timesteps": args.get("timesteps"),
                "bc_steps": args.get("bc_steps"),
                "observation_mode": args.get("observation_mode") or env.get("observation_mode"),
                "frame_dt": env.get("frame_dt"),
                "max_episode_steps": env.get("max_episode_steps"),
                "model": data.get("artifacts", {}).get("model"),
                "train_log": data.get("artifacts", {}).get("train_log"),
            }
        )
    return pd.DataFrame(rows)


def write_html(
    out: Path,
    summary: pd.DataFrame,
    charts: list[Path],
    figures: list[Path],
    videos: list[Path],
    excel: Path,
) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    table = summary.to_html(index=False, float_format=lambda x: f"{x:.3f}", classes="summary")
    def rel(path: Path) -> str:
        return path.resolve().relative_to(out.parent.resolve()).as_posix()

    chart_tags = "\n".join(f'<img src="{rel(chart)}" alt="{chart.name}">' for chart in charts if chart.exists())
    figure_tags = "\n".join(
        f'<figure><img src="{rel(path)}" alt="{path.name}"><figcaption>{path.name}</figcaption></figure>'
        for path in figures
    )
    video_tags = "\n".join(
        f'<figure><img src="{rel(path)}" alt="{path.name}"><figcaption>{path.name}</figcaption></figure>'
        for path in videos
    )
    html = f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Paper-Aligned Landing Final Package</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 0; color: #20242a; background: #f6f7f9; }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 28px 20px 56px; }}
    section {{ margin-top: 24px; padding: 18px; background: white; border: 1px solid #d9dde3; border-radius: 8px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid #e3e7eb; text-align: right; }}
    th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
    img {{ max-width: 100%; border: 1px solid #d9dde3; border-radius: 6px; background: white; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }}
    figcaption {{ margin-top: 6px; font-size: 13px; color: #55606f; }}
  </style>
</head>
<body>
<main>
  <h1>Paper-Aligned Quadrotor Landing Final Package</h1>
  <p>Excel workbook: <a href="{rel(excel)}">{excel.name}</a></p>
  <section>
    <h2>Summary</h2>
    {table}
  </section>
  <section>
    <h2>Charts</h2>
    <div class="grid">{chart_tags}</div>
  </section>
  <section>
    <h2>Trajectory Figures</h2>
    <div class="grid">{figure_tags}</div>
  </section>
  <section>
    <h2>Rollout Videos</h2>
    <div class="grid">{video_tags}</div>
  </section>
</main>
</body>
</html>
"""
    out.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", nargs="+", required=True)
    parser.add_argument("--train-logs", nargs="*", default=[])
    parser.add_argument("--manifests", nargs="*", default=[])
    parser.add_argument("--figures", nargs="*", default=[])
    parser.add_argument("--videos", nargs="*", default=[])
    parser.add_argument("--out-dir", default="artifacts/final_package")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    raw = read_eval_csvs(args.eval)
    summary = summarize(raw)
    by_task = summarize_by_task(raw)
    logs = load_train_logs(args.train_logs)
    manifests = load_manifests(args.manifests)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = out_dir / "summary.csv"
    by_task_csv = out_dir / "by_task.csv"
    raw_csv = out_dir / "raw_eval.csv"
    excel = out_dir / "final_results.xlsx"
    html = out_dir / "index.html"
    summary.to_csv(summary_csv, index=False)
    by_task.to_csv(by_task_csv, index=False)
    raw.to_csv(raw_csv, index=False)

    charts = [
        out_dir / "success_rate.png",
        out_dir / "test_mean_distance.png",
        out_dir / "test_mean_return.png",
        out_dir / "training_return_curve.png",
    ]
    write_success_chart(summary, charts[0])
    write_metric_chart(summary, "mean_distance", "Test Mean Distance", charts[1])
    write_metric_chart(summary, "mean_return", "Test Mean Return", charts[2])
    write_training_curve(logs, charts[3])
    write_excel(excel, summary, by_task, raw, logs, manifests)
    copied_figures = copy_assets(args.figures, out_dir / "assets" / "figures")
    copied_videos = copy_assets(args.videos, out_dir / "assets" / "videos")
    write_html(html, summary, charts, copied_figures, copied_videos, excel)

    print(f"summary={summary_csv}")
    print(f"by_task={by_task_csv}")
    print(f"raw={raw_csv}")
    print(f"excel={excel}")
    print(f"html={html}")


if __name__ == "__main__":
    main()
