#!/usr/bin/env python3
"""Build the final dashboard/package for the balanced baseline benchmark."""

from __future__ import annotations

from pathlib import Path
import shutil
import zipfile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts" / "balanced_baselines_final"
PACKAGE = RUN / "package"
FIGURES = PACKAGE / "figures"
VIDEOS = PACKAGE / "videos"
TRAJECTORIES = PACKAGE / "trajectories"

ALGORITHMS = ["PPO", "DDPG", "TD3", "SAC"]
GROUP_LABELS = {"group1": "G1", "group2": "G2", "g1": "G1", "g2": "G2"}
CONDITIONS = ["nominal", "jitter"]
COLORS = {
    "PPO": "#4C78A8",
    "DDPG": "#F58518",
    "TD3": "#54A24B",
    "SAC": "#B279A2",
}

PAD_HALF_X = 0.45
PAD_HALF_Y = 0.30
LANDING_Z = 0.12


def pct(value: float) -> str:
    return f"{100.0 * float(value):.1f}%"


def meters(value: float) -> str:
    return f"{float(value):.3f} m"


def numeric(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for column in columns:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def prepare_dirs() -> None:
    for path in [PACKAGE, FIGURES, VIDEOS, TRAJECTORIES]:
        path.mkdir(parents=True, exist_ok=True)


def read_final_evaluations() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    for path in sorted((RUN / "final_eval").glob("*.csv")):
        frame = pd.read_csv(path)
        parts = path.stem.split("_")
        algo = parts[0].upper()
        group = GROUP_LABELS.get(parts[1], parts[1].upper())
        condition = parts[2] if len(parts) > 2 else "nominal"
        frame["algorithm"] = algo
        frame["group"] = group
        frame["condition"] = condition
        rows.append(frame)
    if not rows:
        raise SystemExit(f"No final evaluation CSV files found under {RUN / 'final_eval'}")
    raw = pd.concat(rows, ignore_index=True)
    raw = numeric(
        raw,
        [
            "steps",
            "success",
            "paper_horizontal_success",
            "collision",
            "distance",
            "horizontal_distance",
            "vertical_distance",
            "relative_horizontal_speed",
            "relative_vertical_speed",
            "return",
        ],
    )
    summary = (
        raw.groupby(["group", "condition", "algorithm"], as_index=False)
        .agg(
            episodes=("success", "size"),
            success_rate=("success", "mean"),
            paper_horizontal_success_rate=("paper_horizontal_success", "mean"),
            crash_rate=("collision", "mean"),
            mean_distance=("distance", "mean"),
            mean_horizontal_distance=("horizontal_distance", "mean"),
            mean_vertical_distance=("vertical_distance", "mean"),
            mean_relative_horizontal_speed=("relative_horizontal_speed", "mean"),
            mean_relative_vertical_speed=("relative_vertical_speed", "mean"),
            mean_steps=("steps", "mean"),
            mean_return=("return", "mean"),
        )
        .sort_values(["group", "condition", "algorithm"])
    )
    by_task = (
        raw.groupby(["group", "condition", "algorithm", "task"], as_index=False)
        .agg(
            episodes=("success", "size"),
            success_rate=("success", "mean"),
            mean_distance=("distance", "mean"),
            mean_horizontal_distance=("horizontal_distance", "mean"),
            mean_vertical_distance=("vertical_distance", "mean"),
            mean_steps=("steps", "mean"),
            mean_return=("return", "mean"),
        )
        .sort_values(["group", "condition", "algorithm", "task"])
    )
    return raw, summary, by_task


def read_learning_curve() -> pd.DataFrame:
    rows = []
    for group_dir in ["group1", "group2"]:
        for path in sorted((RUN / group_dir / "logs").glob("*_eval.csv")):
            frame = pd.read_csv(path)
            algo = path.stem.replace("_eval", "").upper()
            frame["algorithm"] = algo
            frame["group"] = GROUP_LABELS[group_dir]
            rows.append(frame)
    if not rows:
        return pd.DataFrame()
    data = pd.concat(rows, ignore_index=True)
    return numeric(
        data,
        [
            "step",
            "success_rate",
            "paper_horizontal_success_rate",
            "mean_return",
            "mean_distance",
            "mean_horizontal_distance",
            "mean_vertical_distance",
            "mean_steps",
            "score",
            "saved_best",
        ],
    )


def read_training_episodes() -> pd.DataFrame:
    rows = []
    for group_dir in ["group1", "group2"]:
        for path in sorted((RUN / group_dir / "logs").glob("*_train.csv")):
            frame = pd.read_csv(path)
            algo = path.stem.replace("_train", "").upper()
            frame["algorithm"] = algo
            frame["group"] = GROUP_LABELS[group_dir]
            rows.append(frame)
    if not rows:
        return pd.DataFrame()
    data = pd.concat(rows, ignore_index=True)
    return numeric(data, ["step", "episode_return", "success", "distance", "horizontal_distance", "vertical_distance"])


def ema(values: pd.Series, span: int = 4) -> pd.Series:
    return values.ewm(span=span, adjust=False).mean()


def ordered_algorithms(frame: pd.DataFrame) -> list[str]:
    present = set(frame["algorithm"].astype(str))
    return [algo for algo in ALGORITHMS if algo in present]


def plot_learning_success(learning: pd.DataFrame, group: str) -> Path:
    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    subset = learning[learning["group"].eq(group)]
    for algo in ordered_algorithms(subset):
        frame = subset[subset["algorithm"].eq(algo)].sort_values("step")
        color = COLORS.get(algo, "#555")
        ax.plot(frame["step"], ema(frame["success_rate"]), color=color, linewidth=2.8, label=algo)
    ax.set_title(f"{group} validation success rate")
    ax.set_xlabel("training steps")
    ax.set_ylabel("success rate")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2)
    ax.text(
        0.5,
        -0.16,
        "Validation is performed every 2.5k steps; the figure shows one EMA-smoothed curve per algorithm.",
        ha="center",
        transform=ax.transAxes,
        color="#555",
    )
    fig.tight_layout()
    out = FIGURES / f"{group.lower()}_success_curve.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_learning_metric(learning: pd.DataFrame, group: str, metric: str, ylabel: str, filename: str) -> Path:
    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    subset = learning[learning["group"].eq(group)]
    for algo in ordered_algorithms(subset):
        frame = subset[subset["algorithm"].eq(algo)].sort_values("step")
        color = COLORS.get(algo, "#555")
        ax.plot(frame["step"], ema(frame[metric]), color=color, linewidth=2.8, label=algo)
    ax.set_title(f"{group} {ylabel}")
    ax.set_xlabel("training steps")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2)
    fig.tight_layout()
    out = FIGURES / filename
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_training_return(train: pd.DataFrame, group: str) -> Path:
    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    subset = train[train["group"].eq(group)]
    for algo in ordered_algorithms(subset):
        frame = subset[subset["algorithm"].eq(algo)].sort_values("step")
        color = COLORS.get(algo, "#555")
        ax.plot(
            frame["step"],
            frame["episode_return"].rolling(16, min_periods=1).mean(),
            color=color,
            linewidth=2.4,
            label=algo,
        )
    ax.set_title(f"{group} training return")
    ax.set_xlabel("training steps")
    ax.set_ylabel("episode return")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2)
    fig.tight_layout()
    out = FIGURES / f"{group.lower()}_training_return.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_final_metrics(summary: pd.DataFrame, condition: str) -> Path:
    metrics = [
        ("success_rate", "landing success [%]", 100.0),
        ("paper_horizontal_success_rate", "paper XY [%]", 100.0),
        ("mean_distance", "final distance [m]", 1.0),
        ("mean_horizontal_distance", "horizontal [m]", 1.0),
        ("mean_vertical_distance", "vertical [m]", 1.0),
        ("mean_steps", "steps", 1.0),
    ]
    subset = summary[summary["condition"].eq(condition)].copy()
    algos = ordered_algorithms(subset)
    groups = ["G1", "G2"]
    x = np.arange(len(algos))
    width = 0.36
    fig, axes = plt.subplots(1, len(metrics), figsize=(18, 4.8))
    for ax, (metric, title, scale) in zip(axes, metrics):
        for offset, group in [(-width / 2, "G1"), (width / 2, "G2")]:
            frame = subset[subset["group"].eq(group)].set_index("algorithm")
            values = [float(frame.loc[algo, metric]) * scale if algo in frame.index else np.nan for algo in algos]
            ax.bar(x + offset, values, width, label=group)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(algos, rotation=25)
        ax.grid(True, axis="y", alpha=0.25)
        if metric == "success_rate":
            ax.set_ylim(0, 105)
    axes[0].legend()
    fig.suptitle(f"Final {condition} metrics", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = FIGURES / f"final_{condition}_metrics.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_task_heatmap(by_task: pd.DataFrame, group: str, condition: str) -> Path:
    subset = by_task[(by_task["group"].eq(group)) & (by_task["condition"].eq(condition))]
    if subset.empty:
        return Path()
    pivot = subset.pivot_table(index="algorithm", columns="task", values="success_rate", aggfunc="first")
    pivot = pivot.reindex([algo for algo in ALGORITHMS if algo in pivot.index])
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    image = ax.imshow(pivot.values * 100.0, aspect="auto", vmin=0, vmax=100, cmap="YlGn")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            value = pivot.values[i, j] * 100.0
            ax.text(j, i, f"{value:.0f}%", ha="center", va="center", color="#111", fontsize=9)
    ax.set_title(f"{group} {condition} task-wise success")
    fig.colorbar(image, ax=ax, label="success [%]")
    fig.tight_layout()
    out = FIGURES / f"{group.lower()}_{condition}_task_heatmap.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def set_axes_equal_3d(ax) -> None:
    limits = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()], dtype=float)
    centers = limits.mean(axis=1)
    radius = 0.5 * max(limits[:, 1] - limits[:, 0])
    ax.set_xlim3d([centers[0] - radius, centers[0] + radius])
    ax.set_ylim3d([centers[1] - radius, centers[1] + radius])
    ax.set_zlim3d([max(0.0, centers[2] - radius), centers[2] + radius])


def plot_trajectory_3d_points(csv_path: Path) -> Path:
    tr = pd.read_csv(csv_path)
    tr = numeric(
        tr,
        [
            "time",
            "drone_x",
            "drone_y",
            "drone_z",
            "platform_x",
            "platform_y",
            "platform_z",
            "distance",
            "horizontal_distance",
            "vertical_distance",
        ],
    )
    fig = plt.figure(figsize=(7.8, 6.2))
    ax = fig.add_subplot(111, projection="3d")
    stride = max(1, len(tr) // 80)
    ax.scatter(
        tr["platform_x"].iloc[::stride],
        tr["platform_y"].iloc[::stride],
        tr["platform_z"].iloc[::stride],
        color="#4C78A8",
        s=18,
        alpha=0.82,
        depthshade=False,
        label="platform points",
    )
    ax.plot(tr["drone_x"], tr["drone_y"], tr["drone_z"], color="#E45756", linewidth=2.4, label="UAV path")
    ax.scatter(tr["drone_x"].iloc[0], tr["drone_y"].iloc[0], tr["drone_z"].iloc[0], color="#E45756", s=45, label="UAV start")
    ax.scatter(
        tr["drone_x"].iloc[-1],
        tr["drone_y"].iloc[-1],
        tr["drone_z"].iloc[-1],
        color="#1B9E77",
        marker="*",
        s=180,
        label="final/touchdown",
    )
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title(csv_path.stem.replace("_", " ").upper())
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    set_axes_equal_3d(ax)
    fig.tight_layout()
    out = FIGURES / f"{csv_path.stem}_3d_points.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_trajectory_evidence(csv_path: Path) -> Path:
    tr = pd.read_csv(csv_path)
    tr = numeric(
        tr,
        [
            "time",
            "drone_x",
            "drone_y",
            "drone_z",
            "platform_x",
            "platform_y",
            "platform_z",
            "distance",
            "horizontal_distance",
            "vertical_distance",
        ],
    )
    dx = tr["drone_x"] - tr["platform_x"]
    dy = tr["drone_y"] - tr["platform_y"]
    dz = tr["drone_z"] - tr["platform_z"]
    success_mask = tr["success"].astype(str).str.lower().isin(["true", "1"])
    event_idx = int(success_mask.idxmax()) if success_mask.any() else len(tr) - 1
    event_label = "success" if success_mask.any() else "final"

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    fig.suptitle(csv_path.stem.replace("_", " ").upper(), fontsize=15, fontweight="bold")

    axes[0].scatter(tr["platform_x"], tr["platform_y"], color="#4C78A8", s=12, alpha=0.6, label="platform points")
    axes[0].plot(tr["drone_x"], tr["drone_y"], color="#E45756", linewidth=2.2, label="UAV")
    axes[0].scatter(tr["drone_x"].iloc[0], tr["drone_y"].iloc[0], color="#E45756", s=42, label="UAV start")
    axes[0].scatter(
        tr["drone_x"].iloc[event_idx],
        tr["drone_y"].iloc[event_idx],
        marker="*",
        color="#1B9E77",
        s=150,
        label=event_label,
    )
    axes[0].set_title("World-frame XY")
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].axis("equal")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].add_patch(Rectangle((-PAD_HALF_X, -PAD_HALF_Y), 2 * PAD_HALF_X, 2 * PAD_HALF_Y, fill=False, linewidth=2))
    axes[1].axhline(0, color="#888", linewidth=0.8)
    axes[1].axvline(0, color="#888", linewidth=0.8)
    axes[1].plot(dx, dy, color="#E45756", linewidth=2.2, label="relative UAV path")
    axes[1].scatter(dx.iloc[0], dy.iloc[0], color="#E45756", s=42, label="start")
    axes[1].scatter(dx.iloc[event_idx], dy.iloc[event_idx], marker="*", color="#1B9E77", s=150, label=event_label)
    axes[1].set_title("Platform-relative XY + pad")
    axes[1].set_xlabel("dx [m]")
    axes[1].set_ylabel("dy [m]")
    axes[1].axis("equal")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    axes[2].plot(tr["time"], tr["horizontal_distance"], color="#54A24B", linewidth=2.3, label="horizontal distance")
    axes[2].plot(tr["time"], tr["vertical_distance"], color="#F58518", linewidth=2.3, label="vertical distance")
    axes[2].axhline(PAD_HALF_X, color="#54A24B", linestyle="--", label="x/y practical bound")
    axes[2].axhline(LANDING_Z, color="#F58518", linestyle="--", label="z landing bound")
    axes[2].axvline(tr["time"].iloc[event_idx], color="#1B9E77", linestyle=":", linewidth=2, label=event_label)
    axes[2].set_title("Distance over time")
    axes[2].set_xlabel("time [s]")
    axes[2].set_ylabel("distance [m]")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)
    axes[2].text(
        0.02,
        0.03,
        f"final rel=({dx.iloc[-1]:+.2f}, {dy.iloc[-1]:+.2f}, {dz.iloc[-1]:+.2f}) m\n"
        f"h={tr['horizontal_distance'].iloc[-1]:.2f}m, z={tr['vertical_distance'].iloc[-1]:.2f}m",
        transform=axes[2].transAxes,
        bbox={"facecolor": "white", "edgecolor": "#ccc", "alpha": 0.88},
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = FIGURES / f"{csv_path.stem}_evidence.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def copy_rollouts_and_plot() -> list[dict[str, str]]:
    entries = []
    for path in sorted((RUN / "rollouts").glob("*.csv")):
        target = TRAJECTORIES / path.name
        shutil.copy2(path, target)
        point_plot = plot_trajectory_3d_points(target)
        evidence_plot = plot_trajectory_evidence(target)
        gif_path = path.with_suffix(".gif")
        gif_rel = ""
        if gif_path.exists():
            gif_target = VIDEOS / gif_path.name
            shutil.copy2(gif_path, gif_target)
            gif_rel = f"videos/{gif_target.name}"
        entries.append(
            {
                "name": path.stem,
                "csv": f"trajectories/{target.name}",
                "points": f"figures/{point_plot.name}",
                "evidence": f"figures/{evidence_plot.name}",
                "gif": gif_rel,
            }
        )
    return entries


def write_tables(raw: pd.DataFrame, summary: pd.DataFrame, by_task: pd.DataFrame, learning: pd.DataFrame, train: pd.DataFrame) -> None:
    raw.to_csv(PACKAGE / "balanced_raw_eval.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(PACKAGE / "balanced_summary.csv", index=False, encoding="utf-8-sig")
    by_task.to_csv(PACKAGE / "balanced_by_task.csv", index=False, encoding="utf-8-sig")
    learning.to_csv(PACKAGE / "balanced_learning_curve.csv", index=False, encoding="utf-8-sig")
    train.to_csv(PACKAGE / "balanced_training_episodes.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(PACKAGE / "BALANCED_BASELINE_RESULTS.xlsx") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        by_task.to_excel(writer, sheet_name="TaskResults", index=False)
        learning.to_excel(writer, sheet_name="LearningCurve", index=False)
        train.to_excel(writer, sheet_name="TrainingEpisodes", index=False)
        raw.to_excel(writer, sheet_name="RawEvaluation", index=False)


def format_summary_table(summary: pd.DataFrame) -> str:
    frame = summary.copy()
    frame["Success"] = frame["success_rate"].map(pct)
    frame["Paper XY"] = frame["paper_horizontal_success_rate"].map(pct)
    frame["Mean distance"] = frame["mean_distance"].map(meters)
    frame["Horizontal"] = frame["mean_horizontal_distance"].map(meters)
    frame["Vertical"] = frame["mean_vertical_distance"].map(meters)
    frame["Crash"] = frame["crash_rate"].map(pct)
    frame["Return"] = frame["mean_return"].map(lambda x: f"{float(x):.1f}")
    frame["Steps"] = frame["mean_steps"].map(lambda x: f"{float(x):.1f}")
    return frame[
        [
            "group",
            "condition",
            "algorithm",
            "episodes",
            "Success",
            "Paper XY",
            "Mean distance",
            "Horizontal",
            "Vertical",
            "Crash",
            "Steps",
            "Return",
        ]
    ].to_html(index=False, classes="results-table", border=0)


def write_report(summary: pd.DataFrame) -> None:
    best_rows = summary.sort_values(["condition", "group", "success_rate", "mean_distance"], ascending=[True, True, False, True])
    lines = [
        "# Balanced Baseline 최종 실험 보고서",
        "",
        "## 실험 목적",
        "",
        "기존 raw/cascade 기반 재현 환경에서는 PPO, DDPG, TD3가 거의 0%에 머물러 알고리즘 비교가 어려웠다. 이번 실험은 논문식 Group 1/Group 2 task split은 유지하되, 세 알고리즘이 모두 학습 신호를 받을 수 있도록 공통 benchmark를 완화한 결과이다.",
        "",
        "## 공통 환경",
        "",
        "- 관측값: extended vector observation",
        "- 행동값: velocity-level 4D action `[vx, vy, vz, yaw_rate]`",
        "- 보상: touchdown reward shaping",
        "- 학습/validation 성공 신호: practical landing, `|dx| <= 0.45 m`, `|dy| <= 0.30 m`, `|dz| <= 0.30 m`",
        "- 최종 평가 성공 기준: landing, `|dx| <= 0.45 m`, `|dy| <= 0.30 m`, `0 <= dz <= 0.12 m`, 상대 수평/수직 속도 제한 포함",
        "- 보조 정밀도 지표: paper-horizontal, `sqrt(dx^2 + dy^2) <= sqrt(0.15^2 + 0.15^2)`",
        "- 시작 조건: 플랫폼 기준 `(0.4, 0.0, 0.8) m` 상공/측방에서 시작",
        "- 플랫폼 속도: 원 task 대비 0.4배",
        "- curriculum: line -> line/sine -> line/sine/arc -> all을 모든 알고리즘에 동일 적용",
        "",
        "## 핵심 결과",
        "",
    ]
    for _, row in best_rows.groupby(["group", "condition"], sort=True).head(1).iterrows():
        lines.append(
            f"- {row['group']} {row['condition']}: 최고 성능은 {row['algorithm']}이며 성공률 {pct(row['success_rate'])}, 평균 최종 거리 {meters(row['mean_distance'])}."
        )
    lines.extend(
        [
            "",
            "## 해석",
            "",
            "이 결과는 stricter paper reproduction이 아니라, PPO/DDPG/TD3도 비교 가능하게 만든 공통 학습 가능 benchmark이다. 따라서 졸업논문에서는 두 결과를 구분해 말하는 것이 좋다. stricter setting에서는 표준 baselines가 어렵고, balanced setting에서는 공통 reward/action/curriculum 설계만으로도 알고리즘별 성공률 차이가 나타난다는 결론을 낼 수 있다.",
            "",
            "학습은 성공 신호 희박성을 줄이기 위해 practical 기준으로 안정화했고, 최종 평가는 더 엄격한 landing 기준으로 다시 수행했다. 따라서 최종 표의 success rate는 패드 위 12cm 이내 착륙 조건을 의미한다.",
            "",
            "3D trajectory 그림에서는 플랫폼 궤적을 면이 아니라 파란 점 샘플로 표시했다. 실제 착륙 판정은 3D 그림 하나보다 relative XY plot과 distance-over-time threshold plot을 함께 보는 방식이 더 명확하다.",
        ]
    )
    (PACKAGE / "BALANCED_BASELINE_REPORT_KO.md").write_text("\n".join(lines), encoding="utf-8")


def write_html(summary: pd.DataFrame, trajectory_entries: list[dict[str, str]]) -> None:
    trajectory_html = []
    for entry in trajectory_entries:
        gif = f"<h4>GIF</h4><img src='{entry['gif']}'>" if entry["gif"] else ""
        trajectory_html.append(
            f"""
<div class="card">
<h3>{entry['name']}</h3>
<div class="grid2">
<div><h4>Trajectory evidence</h4><img src="{entry['evidence']}"></div>
<div><h4>3D platform points</h4><img src="{entry['points']}">{gif}</div>
</div>
</div>
"""
        )
    html = f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Balanced Baseline Benchmark</title>
<style>
body{{font-family:Arial,'Noto Sans KR',sans-serif;margin:0;background:#f6f8fb;color:#1f2933;line-height:1.48}}
main{{max-width:1280px;margin:0 auto;padding:28px 20px 52px}}
section{{background:#fff;border:1px solid #d8dee6;border-radius:8px;padding:18px;margin-top:18px}}
h1{{margin:0 0 8px}} h2{{margin:0 0 12px;font-size:21px}} h3{{margin:10px 0 8px;font-size:16px}} h4{{margin:8px 0 6px;font-size:13px}}
img{{max-width:100%;border:1px solid #d8dee6;border-radius:6px;background:white}}
a{{color:#1f66d1}} .links a{{margin-right:14px}}
.note{{background:#eef6ff;border-left:4px solid #1f66d1;padding:12px 14px;border-radius:6px}}
.warn{{background:#fff7e8;border-left:4px solid #f58518;padding:12px 14px;border-radius:6px}}
.grid2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(470px,1fr));gap:14px}}
.card{{border:1px solid #e5eaf0;border-radius:8px;padding:12px;background:#fbfcfe;margin-top:12px}}
.results-table{{width:100%;border-collapse:collapse;font-size:13px}}
.results-table th,.results-table td{{border-bottom:1px solid #e5eaf0;padding:8px;text-align:right;vertical-align:middle}}
.results-table th:first-child,.results-table td:first-child{{text-align:left}}
</style>
</head>
<body><main>
<h1>Balanced Baseline Benchmark</h1>
<p class="links">
<a href="BALANCED_BASELINE_REPORT_KO.md">Korean Report</a>
<a href="BALANCED_BASELINE_RESULTS.xlsx">Excel</a>
<a href="balanced_summary.csv">Summary CSV</a>
<a href="balanced_by_task.csv">Task CSV</a>
<a href="balanced_learning_curve.csv">Learning CSV</a>
</p>

<section>
<h2>1. 실험 요약</h2>
<p class="note">목표는 PPO/DDPG/TD3도 의미 있는 성공률을 보이도록, 모든 알고리즘에 동일한 공통 benchmark를 조성하는 것이다. 학습은 practical landing-zone 성공 신호로 안정화했고, 최종 표/trajectory는 더 엄격한 landing 기준(z <= 0.12m 및 속도 조건)으로 다시 평가했다.</p>
<p class="warn">이 결과는 stricter raw/cascade paper reproduction과 구분해야 한다. 여기서는 알고리즘별 편법 없이 공통 action/reward/curriculum을 완화해 “학습 가능한 비교 benchmark”를 만든 것이다.</p>
{format_summary_table(summary)}
</section>

<section>
<h2>2. Learning Curves</h2>
<div class="grid2">
<div class="card"><h3>G1 success</h3><img src="figures/g1_success_curve.png"></div>
<div class="card"><h3>G2 success</h3><img src="figures/g2_success_curve.png"></div>
<div class="card"><h3>G1 evaluation return</h3><img src="figures/g1_eval_return.png"></div>
<div class="card"><h3>G2 evaluation return</h3><img src="figures/g2_eval_return.png"></div>
<div class="card"><h3>G1 mean final distance</h3><img src="figures/g1_mean_distance.png"></div>
<div class="card"><h3>G2 mean final distance</h3><img src="figures/g2_mean_distance.png"></div>
<div class="card"><h3>G1 training return</h3><img src="figures/g1_training_return.png"></div>
<div class="card"><h3>G2 training return</h3><img src="figures/g2_training_return.png"></div>
</div>
</section>

<section>
<h2>3. Final Metrics</h2>
<div class="grid2">
<div class="card"><h3>Nominal</h3><img src="figures/final_nominal_metrics.png"></div>
<div class="card"><h3>Jitter</h3><img src="figures/final_jitter_metrics.png"></div>
</div>
</section>

<section>
<h2>4. Task-wise Success</h2>
<div class="grid2">
<div class="card"><h3>G1 nominal</h3><img src="figures/g1_nominal_task_heatmap.png"></div>
<div class="card"><h3>G1 jitter</h3><img src="figures/g1_jitter_task_heatmap.png"></div>
<div class="card"><h3>G2 nominal</h3><img src="figures/g2_nominal_task_heatmap.png"></div>
<div class="card"><h3>G2 jitter</h3><img src="figures/g2_jitter_task_heatmap.png"></div>
</div>
</section>

<section>
<h2>5. Trajectory Evidence</h2>
<p class="note">플랫폼 3D trajectory는 파란 점으로 표시했다. 면 패치로 덮지 않기 때문에 UAV 경로와 플랫폼 중심 궤적의 만남을 더 직접적으로 볼 수 있다.</p>
{''.join(trajectory_html)}
</section>
</main></body></html>
"""
    (PACKAGE / "index.html").write_text(html, encoding="utf-8")


def write_zip() -> Path:
    zip_path = RUN / "balanced_baselines_final_package.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in PACKAGE.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(PACKAGE.parent))
    return zip_path


def main() -> None:
    prepare_dirs()
    raw, summary, by_task = read_final_evaluations()
    learning = read_learning_curve()
    train = read_training_episodes()

    write_tables(raw, summary, by_task, learning, train)
    if not learning.empty:
        for group in ["G1", "G2"]:
            plot_learning_success(learning, group)
            plot_learning_metric(learning, group, "mean_return", "evaluation return", f"{group.lower()}_eval_return.png")
            plot_learning_metric(learning, group, "mean_distance", "mean final distance [m]", f"{group.lower()}_mean_distance.png")
    if not train.empty:
        for group in ["G1", "G2"]:
            plot_training_return(train, group)
    for condition in CONDITIONS:
        plot_final_metrics(summary, condition)
        for group in ["G1", "G2"]:
            plot_task_heatmap(by_task, group, condition)
    trajectory_entries = copy_rollouts_and_plot()
    write_report(summary)
    write_html(summary, trajectory_entries)
    zip_path = write_zip()
    print(f"package={PACKAGE / 'index.html'}")
    print(f"excel={PACKAGE / 'BALANCED_BASELINE_RESULTS.xlsx'}")
    print(f"zip={zip_path}")


if __name__ == "__main__":
    main()
