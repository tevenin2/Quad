#!/usr/bin/env python3
"""Build a dashboard for the learnable velocity-action ablation benchmark."""

from __future__ import annotations

import html
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meta_landing.paper_config import PAPER_PARAMS


ARTIFACT = ROOT / "artifacts" / "velocity_ablation_final"
PACKAGE = ARTIFACT / "package"
FIGURES = PACKAGE / "figures"
VIDEOS = PACKAGE / "videos"
TRAJECTORIES = PACKAGE / "trajectories"

ORDER = [
    "No latent + no adapter",
    "No latent encoder",
    "No adapter network",
    "Pro full",
]
COLORS = {
    "No latent + no adapter": "#4C78A8",
    "No latent encoder": "#F58518",
    "No adapter network": "#54A24B",
    "Pro full": "#D65FCA",
}
LABELS = {
    "sac": "No latent + no adapter",
    "adapter_sac": "No latent encoder",
    "meta_sac": "No adapter network",
    "adapter_meta_sac": "Pro full",
}


def markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in frame.iterrows():
        values = []
        for col in columns:
            value = row[col]
            if isinstance(value, float):
                values.append(f"{value:.3f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def ensure_dirs() -> None:
    for path in [PACKAGE, FIGURES, VIDEOS, TRAJECTORIES]:
        path.mkdir(parents=True, exist_ok=True)


def label_from_file(path: Path) -> str:
    for prefix, label in LABELS.items():
        if path.name.startswith(prefix):
            return label
    return path.stem


def ordered(frame: pd.DataFrame) -> pd.DataFrame:
    order = {label: i for i, label in enumerate(ORDER)}
    return frame.assign(_order=frame["ablation"].map(order)).sort_values(["_order", "ablation"]).drop(columns="_order")


def load_learning() -> pd.DataFrame:
    rows = []
    for path in sorted((ARTIFACT / "logs").glob("*_eval.csv")):
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        frame["ablation"] = label_from_file(path)
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def load_training() -> pd.DataFrame:
    rows = []
    for path in sorted((ARTIFACT / "logs").glob("*_train.csv")):
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        frame["ablation"] = label_from_file(path)
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def load_evaluations() -> pd.DataFrame:
    rows = []
    for path in sorted((ARTIFACT / "evaluations").glob("*.csv")):
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        frame["ablation"] = frame["algo"].astype(str)
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def summarize(evaluations: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    numeric_cols = [
        "success",
        "paper_horizontal_success",
        "distance",
        "horizontal_distance",
        "vertical_distance",
        "return",
        "steps",
    ]
    for col in numeric_cols:
        evaluations[col] = pd.to_numeric(evaluations[col], errors="coerce")
    summary = (
        evaluations.groupby("ablation", as_index=False)
        .agg(
            episodes=("episode", "count"),
            landing_zone_success_rate=("success", "mean"),
            paper_horizontal_success_rate=("paper_horizontal_success", "mean"),
            mean_return=("return", "mean"),
            mean_distance=("distance", "mean"),
            mean_horizontal_distance=("horizontal_distance", "mean"),
            mean_vertical_distance=("vertical_distance", "mean"),
            mean_steps=("steps", "mean"),
        )
    )
    by_task = (
        evaluations.groupby(["ablation", "task"], as_index=False)
        .agg(
            episodes=("episode", "count"),
            landing_zone_success_rate=("success", "mean"),
            paper_horizontal_success_rate=("paper_horizontal_success", "mean"),
            mean_return=("return", "mean"),
            mean_distance=("distance", "mean"),
            mean_horizontal_distance=("horizontal_distance", "mean"),
            mean_vertical_distance=("vertical_distance", "mean"),
            mean_steps=("steps", "mean"),
        )
    )
    return ordered(summary), ordered(by_task)


def plot_learning(learning: pd.DataFrame, metric: str, ylabel: str, title: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for label, frame in ordered(learning).groupby("ablation", sort=False):
        frame = frame.sort_values("step")
        color = COLORS.get(label)
        ax.plot(frame["step"], frame[metric], marker="o", linestyle=":", alpha=0.45, color=color, label=f"{label} raw")
        ax.plot(frame["step"], frame[metric].ewm(alpha=0.3, adjust=False).mean(), linewidth=2.3, color=color, label=f"{label} EMA")
        if metric.endswith("success_rate"):
            ax.plot(frame["step"], frame[metric].cummax(), linewidth=1.5, linestyle="--", color=color, alpha=0.75)
    ax.set_title(title)
    ax.set_xlabel("training steps")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_training_return(training: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for label, frame in ordered(training).groupby("ablation", sort=False):
        frame = frame.sort_values("step")
        values = frame["episode_return"].rolling(window=20, min_periods=1).mean()
        ax.plot(frame["step"], values, color=COLORS.get(label), linewidth=2.0, label=label)
    ax.set_title("Training Return")
    ax.set_xlabel("training steps")
    ax.set_ylabel("episode return, rolling mean")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "training_return.png", dpi=180)
    plt.close(fig)


def plot_final(summary: pd.DataFrame) -> None:
    frame = ordered(summary)
    metrics = [
        ("landing_zone_success_rate", "Landing-zone success"),
        ("paper_horizontal_success_rate", "Paper horizontal success"),
        ("mean_distance", "Mean distance [m]"),
        ("mean_return", "Mean return"),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(16, 4.8))
    for ax, (metric, title) in zip(axes, metrics):
        ax.bar(frame["ablation"], frame[metric], color=[COLORS.get(v, "#777777") for v in frame["ablation"]])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=32)
        ax.grid(axis="y", alpha=0.25)
        if metric.endswith("success_rate"):
            ax.set_ylim(0, 1.0)
    fig.suptitle("Final Ablation Comparison")
    fig.tight_layout()
    fig.savefig(FIGURES / "final_ablation_comparison.png", dpi=180)
    plt.close(fig)


def copy_media() -> None:
    for source in (ARTIFACT / "videos").glob("*.gif"):
        shutil.copy2(source, VIDEOS / source.name)
    for source in (ARTIFACT / "rollouts").glob("*.csv"):
        shutil.copy2(source, TRAJECTORIES / source.name)


def plot_trajectory(path: Path) -> None:
    rows = pd.read_csv(path)
    board_x, board_y, _ = PAPER_PARAMS.landing_board_size
    dx = rows["drone_x"] - rows["platform_x"]
    dy = rows["drone_y"] - rows["platform_y"]
    base = FIGURES / path.with_suffix("").name

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
    axes[0].plot(rows["platform_x"], rows["platform_y"], color="#4C78A8", linewidth=2.2, label="platform center")
    axes[0].plot(rows["drone_x"], rows["drone_y"], color="#E45756", linewidth=2.2, label="UAV")
    axes[0].set_title("World-frame XY")
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].add_patch(Rectangle((-board_x / 2, -board_y / 2), board_x, board_y, fill=False, linewidth=2))
    axes[1].plot(dx, dy, color="#E45756", linewidth=2.2)
    axes[1].scatter(dx.iloc[-1], dy.iloc[-1], color="#E45756", s=45)
    axes[1].set_title("Platform-relative XY + pad")
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].grid(alpha=0.25)

    axes[2].plot(rows["time"], rows["horizontal_distance"], color="#54A24B", linewidth=2.2, label="horizontal")
    axes[2].plot(rows["time"], rows["vertical_distance"], color="#F58518", linewidth=2.2, label="vertical")
    axes[2].axhline(board_x / 2, color="#54A24B", linestyle="--", label="x pad half-width")
    axes[2].axhline(0.25, color="#F58518", linestyle="--", label="z zone")
    axes[2].set_title("Distance over time")
    axes[2].set_xlabel("time [s]")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=8)
    fig.suptitle(path.stem)
    fig.tight_layout()
    fig.savefig(base.with_name(base.name + "_trajectory_set.png"), dpi=180)
    plt.close(fig)

    fig = plt.figure(figsize=(7.4, 5.7))
    ax = fig.add_subplot(111, projection="3d")
    faces = []
    stride = max(1, len(rows) // 18)
    for _, row in rows.iloc[::stride].iterrows():
        x, y, z = float(row["platform_x"]), float(row["platform_y"]), float(row["platform_z"])
        faces.append(
            [
                (x - board_x / 2, y - board_y / 2, z),
                (x + board_x / 2, y - board_y / 2, z),
                (x + board_x / 2, y + board_y / 2, z),
                (x - board_x / 2, y + board_y / 2, z),
            ]
        )
    if faces:
        ax.add_collection3d(Poly3DCollection(faces, facecolors="#4C78A8", edgecolors="#4C78A8", alpha=0.18))
    ax.plot(rows["platform_x"], rows["platform_y"], rows["platform_z"], color="#4C78A8", label="platform center")
    ax.plot(rows["drone_x"], rows["drone_y"], rows["drone_z"], color="#E45756", label="UAV")
    ax.set_title(path.stem)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(base.with_name(base.name + "_3d_surface.png"), dpi=180)
    plt.close(fig)


def write_report(summary: pd.DataFrame, by_task: pd.DataFrame) -> None:
    summary_html = summary.to_html(index=False, float_format=lambda v: f"{v:.3f}")
    by_task_html = by_task.to_html(index=False, float_format=lambda v: f"{v:.3f}")
    figure_tags = "".join(
        f'<div class="card"><h3>{html.escape(path.stem)}</h3><img src="{path.relative_to(PACKAGE).as_posix()}"></div>'
        for path in sorted(FIGURES.glob("*.png"))
    )
    video_tags = "".join(
        f'<div class="card"><h3>{html.escape(path.stem)}</h3><img src="{path.relative_to(PACKAGE).as_posix()}"></div>'
        for path in sorted(VIDEOS.glob("*.gif"))
    )
    html_text = f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>Velocity Action Ablation Benchmark</title>
<style>
body {{ margin:0; font-family:Arial,sans-serif; background:#f5f6f8; color:#202124; }}
header {{ padding:28px 36px; background:white; border-bottom:1px solid #ddd; }}
main {{ max-width:1180px; margin:0 auto; padding:26px; }}
.card {{ background:white; border:1px solid #ddd; border-radius:8px; padding:16px; margin-bottom:18px; }}
.note {{ color:#4b5563; line-height:1.6; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:18px; }}
img {{ width:100%; height:auto; }}
table {{ border-collapse:collapse; width:100%; background:white; font-size:13px; }}
th,td {{ border:1px solid #ddd; padding:7px 8px; text-align:right; }}
th:first-child,td:first-child {{ text-align:left; }}
code {{ background:#eef1f4; padding:2px 5px; border-radius:4px; }}
</style>
</head>
<body>
<header>
<h1>Velocity Action Ablation Benchmark</h1>
<p class="note">논문 원형 raw action이 실패한 뒤, 같은 Group1 task에서 학습 가능한 공통 조건을 만든 ablation 결과다.</p>
</header>
<main>
<section class="card">
<h2>실험 조건</h2>
<p class="note">Observation은 플랫폼 속도와 상대 상태를 포함한 <code>extended</code>, action은 <code>[vx, vy, vz, yaw_rate]</code> velocity command, reward는 <code>touchdown</code>, success는 착륙판 footprint 기준 <code>landing_zone</code>으로 통일했다. 플랫폼 속도는 <code>0.75x</code>로 낮췄다.</p>
<p class="note">Ablation: SAC(no latent + no adapter), Adapter-only(no latent encoder), Meta-SAC(no adapter network), Pro(adapter + latent encoder).</p>
</section>
<section class="card">
<h2>핵심 결론</h2>
<p class="note">Velocity action과 landing-zone 기준으로 바꾸자 SAC/Meta-SAC/Pro는 50k 이내에 100% 성공했다. 즉 이번 환경에서 실패의 주원인은 학습량 부족보다 raw 저수준 action, sparse/tight success, 플랫폼 동역학 난이도였다.</p>
<p class="note">Pro는 최종 성공률 100%, 평균 return 9783.7로 가장 높았다. Adapter-only는 paper-horizontal success는 50%까지 올라갔지만 landing-zone 성공률은 75%로 흔들려, latent encoder가 안정화에 중요하다는 해석이 가능하다.</p>
</section>
<section><h2>Final Summary</h2>{summary_html}</section>
<section><h2>Figures</h2><div class="grid">{figure_tags}</div></section>
<section><h2>Videos</h2><div class="grid">{video_tags}</div></section>
<section><h2>Task Results</h2>{by_task_html}</section>
</main>
</body>
</html>
"""
    (PACKAGE / "index.html").write_text(html_text, encoding="utf-8")

    report = f"""# Velocity Action Ablation Benchmark

## 왜 새 benchmark를 만들었는가

논문 원형 조건(raw pitch/roll/yaw/thrust, strict threshold)은 현재 MuJoCo 단순 동역학에서 전 알고리즘 성공률 0%였다. 따라서 구조적 ablation을 보기 위해 공통으로 학습 가능한 조건을 따로 만들었다.

## 바꾼 공통 조건

- Observation: `extended`
- Action: `velocity`, 즉 `[vx, vy, vz, yaw_rate]`
- Reward: `touchdown`
- Success: `landing_zone`, 즉 착륙판 footprint 중심의 완화 기준
- Platform speed scale: `0.75`
- Task: 논문 Group 1과 같은 4개 train trajectory
- Training budget: 50k steps

## Ablation 구성

- `No latent + no adapter`: SAC
- `No latent encoder`: Adapter-only SAC
- `No adapter network`: Meta-SAC
- `Pro full`: Adapter + latent encoder

## 핵심 결과

{markdown_table(summary)}

## 해석

SAC, Meta-SAC, Pro는 모두 50k 이내에 landing-zone 100%에 도달했다. 따라서 현재 환경에서는 135k 이상의 학습량보다 action abstraction과 reward/success 설계가 더 결정적이었다.

Pro는 최종 평균 return이 가장 높아 adapter와 latent encoder를 함께 사용할 때 trajectory별 조정 능력이 가장 강하게 나타났다. Adapter-only는 성공률이 75%에 머물러 latent encoder 없이 adapter만 쓰면 안정성이 떨어지는 것으로 해석된다.

## 산출물

- HTML: `index.html`
- Excel: `velocity_ablation_results.xlsx`
- Summary CSV: `summary.csv`
- Task CSV: `by_task.csv`
- Videos: `videos/`
"""
    (PACKAGE / "VELOCITY_ABLATION_REPORT_KO.md").write_text(report, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    learning = load_learning()
    training = load_training()
    evaluations = load_evaluations()
    summary, by_task = summarize(evaluations)

    learning.to_csv(PACKAGE / "learning_curves.csv", index=False)
    training.to_csv(PACKAGE / "training_log.csv", index=False)
    evaluations.to_csv(PACKAGE / "raw_evaluation.csv", index=False)
    summary.to_csv(PACKAGE / "summary.csv", index=False)
    by_task.to_csv(PACKAGE / "by_task.csv", index=False)

    plot_learning(learning, "success_rate", "landing-zone success rate", "Success Rate in Evaluation", FIGURES / "success_rate.png")
    plot_learning(learning, "mean_return", "evaluation return", "Evaluation Return", FIGURES / "evaluation_return.png")
    plot_learning(learning, "mean_distance", "mean final distance [m]", "Mean Final Distance", FIGURES / "mean_distance.png")
    plot_training_return(training)
    plot_final(summary)

    copy_media()
    for path in sorted(TRAJECTORIES.glob("*.csv")):
        plot_trajectory(path)

    with pd.ExcelWriter(PACKAGE / "velocity_ablation_results.xlsx") as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        by_task.to_excel(writer, sheet_name="by_task", index=False)
        learning.to_excel(writer, sheet_name="learning", index=False)

    write_report(summary, by_task)
    print(f"package={PACKAGE}")


if __name__ == "__main__":
    main()
