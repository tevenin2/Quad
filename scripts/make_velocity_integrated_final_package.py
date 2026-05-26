#!/usr/bin/env python3
"""Package the velocity-action final benchmark into HTML, report, Excel, and zip."""

from __future__ import annotations

import html
import json
import shutil
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts" / "velocity_integrated_final"
PACKAGE = RUN / "package"
FIGURES = PACKAGE / "figures"
VIDEOS = PACKAGE / "videos"
DATA = PACKAGE / "data"
TRAJECTORIES = PACKAGE / "trajectories"

ALGO_ORDER = [
    "PPO",
    "DDPG",
    "TD3",
    "SAC",
    "PRO w/o adapter network",
    "PRO w/o latent encoder",
    "PRO w/o latent encoder and adapter network",
    "PRO",
]
COLORS = {
    "PPO": "#4C78A8",
    "DDPG": "#F58518",
    "TD3": "#54A24B",
    "SAC": "#B279A2",
    "PRO": "#E45756",
    "PRO w/o adapter network": "#72B7B2",
    "PRO w/o latent encoder": "#EECA3B",
    "PRO w/o latent encoder and adapter network": "#9D755D",
}
PAD_X = 0.45
PAD_Y = 0.30
LANDING_Z = 0.12


def ensure_dirs() -> None:
    if PACKAGE.exists():
        shutil.rmtree(PACKAGE)
    for path in [PACKAGE, FIGURES, VIDEOS, DATA, TRAJECTORIES]:
        path.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def as_num(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for col in columns:
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


def pct(value: float) -> str:
    return f"{100.0 * float(value):.1f}%"


def algo_from_path(path: Path) -> str:
    name = path.stem
    if name.startswith("adapter_meta_sac"):
        return "PRO"
    if name.startswith("meta_sac"):
        return "PRO w/o adapter network"
    if name.startswith("adapter_sac"):
        return "PRO w/o latent encoder"
    if name.startswith("sac"):
        return "SAC"
    if name.startswith("ppo"):
        return "PPO"
    if name.startswith("ddpg"):
        return "DDPG"
    if name.startswith("td3"):
        return "TD3"
    return name


def order_algos(frame: pd.DataFrame, column: str = "algorithm") -> list[str]:
    present = list(dict.fromkeys(frame[column].astype(str).tolist()))
    return [algo for algo in ALGO_ORDER if algo in present] + [algo for algo in present if algo not in ALGO_ORDER]


def collect_learning(group: str) -> pd.DataFrame:
    rows = []
    for path in sorted((RUN / group / "logs").glob("*_eval.csv")):
        frame = read_csv(path)
        frame["algorithm"] = algo_from_path(path)
        if group == "ablation" and frame["algorithm"].eq("SAC").any():
            frame["algorithm"] = frame["algorithm"].replace({"SAC": "PRO w/o latent encoder and adapter network"})
        frame["group"] = group
        rows.append(frame)
    if not rows:
        return pd.DataFrame()
    return as_num(
        pd.concat(rows, ignore_index=True),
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
        ],
    )


def collect_training(group: str) -> pd.DataFrame:
    rows = []
    for path in sorted((RUN / group / "logs").glob("*_train.csv")):
        frame = read_csv(path)
        if frame.empty:
            continue
        frame["algorithm"] = algo_from_path(path)
        if group == "ablation" and frame["algorithm"].eq("SAC").any():
            frame["algorithm"] = frame["algorithm"].replace({"SAC": "PRO w/o latent encoder and adapter network"})
        frame["group"] = group
        rows.append(frame)
    if not rows:
        return pd.DataFrame()
    return as_num(pd.concat(rows, ignore_index=True), ["step", "episode_return", "success", "distance"])


def collect_evaluations(group: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for path in sorted((RUN / group / "evaluations").glob("*.csv")):
        frame = read_csv(path)
        if frame.empty:
            continue
        frame["group"] = group
        if "algo" not in frame:
            frame["algo"] = algo_from_path(path)
        rows.append(frame)
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    raw = pd.concat(rows, ignore_index=True)
    raw["split"] = group
    raw = as_num(
        raw,
        [
            "episode",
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
    for col in ["relative_horizontal_speed", "relative_vertical_speed"]:
        if col not in raw:
            raw[col] = np.nan
    summary = (
        raw.groupby(["group", "algo", "split"], as_index=False)
        .agg(
            episodes=("success", "size"),
            success_rate=("success", "mean"),
            paper_horizontal_success_rate=("paper_horizontal_success", "mean"),
            crash_rate=("collision", "mean"),
            mean_return=("return", "mean"),
            mean_distance=("distance", "mean"),
            mean_horizontal_distance=("horizontal_distance", "mean"),
            mean_vertical_distance=("vertical_distance", "mean"),
            mean_relative_horizontal_speed=("relative_horizontal_speed", "mean"),
            mean_relative_vertical_speed=("relative_vertical_speed", "mean"),
            mean_steps=("steps", "mean"),
        )
        .sort_values(["group", "algo"])
    )
    by_task = (
        raw.groupby(["group", "algo", "split", "task"], as_index=False)
        .agg(
            episodes=("success", "size"),
            success_rate=("success", "mean"),
            paper_horizontal_success_rate=("paper_horizontal_success", "mean"),
            mean_return=("return", "mean"),
            mean_distance=("distance", "mean"),
            mean_horizontal_distance=("horizontal_distance", "mean"),
            mean_vertical_distance=("vertical_distance", "mean"),
            mean_relative_horizontal_speed=("relative_horizontal_speed", "mean"),
            mean_relative_vertical_speed=("relative_vertical_speed", "mean"),
            mean_steps=("steps", "mean"),
        )
        .sort_values(["group", "algo", "task"])
    )
    return summary, by_task


def smooth(values: pd.Series, span: int = 8) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").ewm(span=span, adjust=False).mean()


def plot_learning_line(learning: pd.DataFrame, group: str, metric: str, ylabel: str, out_name: str) -> None:
    subset = learning[learning["group"].eq(group)]
    if subset.empty:
        return
    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    for algo in order_algos(subset):
        frame = subset[subset["algorithm"].eq(algo)].sort_values("step")
        ax.plot(frame["step"], smooth(frame[metric]), linewidth=2.5, color=COLORS.get(algo), label=algo)
    ax.set_title(f"{group.upper()} {ylabel}")
    ax.set_xlabel("training steps")
    ax.set_ylabel(ylabel)
    if "success" in metric:
        ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.28)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / out_name, dpi=180)
    plt.close(fig)


def plot_training_return(training: pd.DataFrame, group: str) -> None:
    subset = training[training["group"].eq(group)]
    if subset.empty:
        return
    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    for algo in order_algos(subset):
        frame = subset[subset["algorithm"].eq(algo)].sort_values("step")
        ax.plot(
            frame["step"],
            pd.to_numeric(frame["episode_return"], errors="coerce").rolling(18, min_periods=1).mean(),
            linewidth=2.3,
            color=COLORS.get(algo),
            label=algo,
        )
    ax.set_title(f"{group.upper()} training return")
    ax.set_xlabel("training steps")
    ax.set_ylabel("episode return")
    ax.grid(True, alpha=0.28)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{group}_training_return.png", dpi=180)
    plt.close(fig)


def plot_final_bars(summary: pd.DataFrame, group: str) -> None:
    frame = summary[summary["group"].eq(group)].copy()
    if frame.empty:
        return
    order = order_algos(frame, "algo")
    frame["algo"] = pd.Categorical(frame["algo"], categories=order, ordered=True)
    frame = frame.sort_values("algo")
    labels = frame["algo"].astype(str).tolist()
    x = np.arange(len(frame))
    fig, axes = plt.subplots(1, 4, figsize=(18.0, 4.6))
    axes[0].bar(x, frame["success_rate"], color=[COLORS.get(v, "#777") for v in labels])
    axes[0].set_title("Landing success rate")
    axes[0].set_ylim(0, 1.05)
    axes[1].bar(x, frame["mean_return"], color=[COLORS.get(v, "#777") for v in labels])
    axes[1].set_title("Evaluation return")
    axes[2].bar(x, frame["mean_distance"], color=[COLORS.get(v, "#777") for v in labels])
    axes[2].set_title("Mean final distance [m]")
    axes[3].bar(x, frame["mean_relative_vertical_speed"], color=[COLORS.get(v, "#777") for v in labels])
    axes[3].set_title("Relative vertical speed [m/s]")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=22, ha="right")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(f"{group.upper()} final comparison")
    fig.tight_layout()
    fig.savefig(FIGURES / f"{group}_final_comparison.png", dpi=180)
    plt.close(fig)


def equal_3d(ax, xs: pd.Series, ys: pd.Series, zs: pd.Series) -> None:
    ranges = [float(xs.max() - xs.min()), float(ys.max() - ys.min()), float(zs.max() - zs.min())]
    radius = max(max(ranges) / 2.0, 0.7)
    cx = float((xs.max() + xs.min()) / 2.0)
    cy = float((ys.max() + ys.min()) / 2.0)
    cz = float((zs.max() + zs.min()) / 2.0)
    ax.set_xlim(cx - radius, cx + radius)
    ax.set_ylim(cy - radius, cy + radius)
    ax.set_zlim(max(0.0, cz - radius), cz + radius)


def plot_trajectory(csv_path: Path) -> None:
    tr = read_csv(csv_path)
    tr = as_num(
        tr,
        [
            "time",
            "drone_x",
            "drone_y",
            "drone_z",
            "platform_x",
            "platform_y",
            "platform_z",
            "horizontal_distance",
            "vertical_distance",
            "relative_horizontal_speed",
            "relative_vertical_speed",
        ],
    )
    name = csv_path.stem
    dx = tr["drone_x"] - tr["platform_x"]
    dy = tr["drone_y"] - tr["platform_y"]
    dz = tr["drone_z"] - tr["platform_z"]

    fig = plt.figure(figsize=(7.6, 6.2))
    ax = fig.add_subplot(111, projection="3d")
    stride = max(1, len(tr) // 100)
    ax.scatter(
        tr["platform_x"].iloc[::stride],
        tr["platform_y"].iloc[::stride],
        tr["platform_z"].iloc[::stride],
        color="#4C78A8",
        s=17,
        alpha=0.8,
        depthshade=False,
        label="platform points",
    )
    ax.plot(tr["drone_x"], tr["drone_y"], tr["drone_z"], color="#E45756", linewidth=2.5, label="UAV")
    ax.scatter(tr["drone_x"].iloc[0], tr["drone_y"].iloc[0], tr["drone_z"].iloc[0], marker="^", color="#E45756", s=60, label="start")
    ax.scatter(tr["drone_x"].iloc[-1], tr["drone_y"].iloc[-1], tr["drone_z"].iloc[-1], marker="*", color="#1B9E77", s=150, label="final")
    equal_3d(ax, pd.concat([tr["platform_x"], tr["drone_x"]]), pd.concat([tr["platform_y"], tr["drone_y"]]), pd.concat([tr["platform_z"], tr["drone_z"]]))
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title(name.replace("_", " "))
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}_3d_points.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 4.8))
    axes[0].scatter(tr["platform_x"], tr["platform_y"], color="#4C78A8", s=10, alpha=0.65, label="platform points")
    axes[0].plot(tr["drone_x"], tr["drone_y"], color="#E45756", linewidth=2.2, label="UAV")
    axes[0].scatter(tr["drone_x"].iloc[-1], tr["drone_y"].iloc[-1], color="#1B9E77", marker="*", s=130)
    axes[0].axis("equal")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[0].set_title("World-frame XY")

    axes[1].add_patch(Rectangle((-PAD_X, -PAD_Y), 2 * PAD_X, 2 * PAD_Y, fill=False, color="#111827", linewidth=2.0))
    axes[1].plot(dx, dy, color="#E45756", linewidth=2.2)
    axes[1].scatter(dx.iloc[0], dy.iloc[0], marker="^", color="#E45756", s=55)
    axes[1].scatter(dx.iloc[-1], dy.iloc[-1], marker="*", color="#1B9E77", s=130)
    axes[1].axhline(0, color="#888", linewidth=0.8)
    axes[1].axvline(0, color="#888", linewidth=0.8)
    axes[1].axis("equal")
    axes[1].grid(True, alpha=0.3)
    axes[1].set_title("Platform-relative XY + pad")

    axes[2].plot(tr["time"], tr["horizontal_distance"], color="#54A24B", linewidth=2.3, label="horizontal")
    axes[2].plot(tr["time"], tr["vertical_distance"], color="#F58518", linewidth=2.3, label="vertical")
    if "relative_vertical_speed" in tr:
        axes[2].plot(tr["time"], tr["relative_vertical_speed"], color="#B279A2", linewidth=1.6, label="rel |vz|")
    axes[2].axhline(np.linalg.norm([PAD_X, PAD_Y]), color="#54A24B", linestyle="--", label="pad diagonal")
    axes[2].axhline(LANDING_Z, color="#F58518", linestyle="--", label="landing z")
    axes[2].axhline(0.80, color="#B279A2", linestyle="--", label="landing speed")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)
    axes[2].set_title("Distance and speed over time")
    axes[2].text(
        0.02,
        0.03,
        f"final rel=({dx.iloc[-1]:+.2f}, {dy.iloc[-1]:+.2f}, {dz.iloc[-1]:+.2f}) m",
        transform=axes[2].transAxes,
        bbox={"facecolor": "white", "edgecolor": "#ccc", "alpha": 0.9},
        fontsize=9,
    )
    fig.suptitle(name.replace("_", " "))
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}_trajectory_evidence.png", dpi=180)
    plt.close(fig)


def copy_and_plot_rollouts() -> None:
    for path in sorted((RUN / "rollouts").glob("*.csv")):
        target = TRAJECTORIES / path.name
        shutil.copy2(path, target)
        plot_trajectory(target)
    for path in sorted((RUN / "videos").glob("*.gif")):
        shutil.copy2(path, VIDEOS / path.name)


def md_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "No data."
    lines = ["| " + " | ".join(frame.columns) + " |", "| " + " | ".join("---" for _ in frame.columns) + " |"]
    for _, row in frame.iterrows():
        values = []
        for col in frame.columns:
            value = row[col]
            if "rate" in col.lower() or col in {"success_rate", "crash_rate"}:
                values.append(pct(float(value)))
            elif isinstance(value, float):
                values.append(f"{value:.3f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def markdown_to_html(markdown: str) -> str:
    parts: list[str] = []
    table_lines: list[str] = []
    in_pre = False

    def flush_table() -> None:
        nonlocal table_lines
        if not table_lines:
            return
        rows = [row.strip("|").split("|") for row in table_lines if "---" not in row]
        parts.append("<table>")
        for idx, row in enumerate(rows):
            tag = "th" if idx == 0 else "td"
            parts.append("<tr>" + "".join(f"<{tag}>{html.escape(cell.strip())}</{tag}>" for cell in row) + "</tr>")
        parts.append("</table>")
        table_lines = []

    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            flush_table()
            parts.append("</pre>" if in_pre else "<pre>")
            in_pre = not in_pre
            continue
        if in_pre:
            parts.append(html.escape(line))
            continue
        if stripped.startswith("|"):
            table_lines.append(stripped)
            continue
        flush_table()
        if stripped.startswith("# "):
            parts.append(f"<h1>{html.escape(stripped[2:])}</h1>")
        elif stripped.startswith("## "):
            parts.append(f"<h2>{html.escape(stripped[3:])}</h2>")
        elif stripped.startswith("- "):
            parts.append(f"<p>• {html.escape(stripped[2:])}</p>")
        elif stripped:
            parts.append(f"<p>{html.escape(stripped)}</p>")
    flush_table()
    return "\n".join(parts)


def leader_text(summary: pd.DataFrame, group: str) -> str:
    frame = summary[summary["group"].eq(group)].copy()
    if frame.empty:
        return "No result."
    if group == "ablation":
        pro = frame[frame["algo"].eq("PRO")]
        best = frame.sort_values(["success_rate", "paper_horizontal_success_rate", "mean_distance"], ascending=[False, False, True]).iloc[0]
        if not pro.empty:
            row = pro.iloc[0]
            return (
                f"PRO ({pct(row['success_rate'])}, paper-horizontal {pct(row['paper_horizontal_success_rate'])}, "
                f"mean distance {row['mean_distance']:.3f} m); lowest distance: "
                f"{best['algo']} ({best['mean_distance']:.3f} m)"
            )
    frame = frame.sort_values(["success_rate", "mean_distance", "mean_return"], ascending=[False, True, False])
    row = frame.iloc[0]
    return f"{row['algo']} ({pct(row['success_rate'])}, mean distance {row['mean_distance']:.3f} m)"


def write_data(summary: pd.DataFrame, by_task: pd.DataFrame, learning: pd.DataFrame, training: pd.DataFrame) -> None:
    summary.to_csv(DATA / "summary.csv", index=False, encoding="utf-8-sig")
    by_task.to_csv(DATA / "by_task.csv", index=False, encoding="utf-8-sig")
    learning.to_csv(DATA / "learning_curves.csv", index=False, encoding="utf-8-sig")
    training.to_csv(DATA / "training_episodes.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(PACKAGE / "VELOCITY_INTEGRATED_FINAL_RESULTS.xlsx") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        by_task.to_excel(writer, sheet_name="TaskResults", index=False)
        learning.to_excel(writer, sheet_name="LearningCurves", index=False)
        training.to_excel(writer, sheet_name="TrainingEpisodes", index=False)


def write_report(summary: pd.DataFrame) -> None:
    table_cols = [
        "group",
        "algo",
        "split",
        "episodes",
        "success_rate",
        "paper_horizontal_success_rate",
        "mean_return",
        "mean_distance",
        "mean_horizontal_distance",
        "mean_vertical_distance",
        "mean_relative_vertical_speed",
        "mean_steps",
    ]
    table = summary[[col for col in table_cols if col in summary]].copy() if not summary.empty else pd.DataFrame()
    report = f"""# Velocity Action 기반 최종 통합 실험 보고서

## 실험 구조

이번 최종본은 기존 heuristic warm-start 결과를 폐기하고, pure RL 비교가 가능하도록 고수준 velocity action으로 재구성했다.

- Simulation 1 / Group 1: PPO, DDPG, TD3, SAC, PRO를 4개 Group-1 trajectory에서 학습 및 평가.
- Simulation 2 / Group 2: 동일한 5개 알고리즘을 8개 train trajectory에서 학습하고 4개 unseen trajectory에서 평가.
- Simulation 3 / Ablation: `PRO w/o adapter network`, `PRO w/o latent encoder`, `PRO w/o latent encoder and adapter network`, `PRO` 비교.

## 논문 대비 변경점

- 유지한 것: 논문식 task 구조, 2.5 m 시작 높이, 이동 플랫폼 trajectory family, 상대 위치/속도 기반 관측, landing reward의 거리/속도/부드러운 제어 해석.
- 변경한 것: action을 논문의 `pitch / roll / yaw-rate / thrust`에서 `[v_x, v_y, v_z, yaw_rate]` velocity command로 바꾸었다.
- 해석: 본 실험은 저수준 자세제어까지 end-to-end로 학습하는 원논문 그대로의 재현이 아니라, 내부 저수준 제어기는 존재한다고 보고 outer-loop guidance policy를 RL로 학습한 비교 실험이다.
- 금지한 것: heuristic warm-start, behavior cloning, residual controller, demo replay는 사용하지 않았다.

## 환경 설정

- 시작 위치: 플랫폼 중심 기준 `(0.0, 0.0, 2.4) m`, 플랫폼 z=0.1m를 포함하면 약 2.5m 높이.
- 저장된 PRO rollout CSV 기준 실제 초기 world z는 `2.5 m`, 플랫폼 z는 `0.1 m`, 플랫폼 대비 상대 높이는 `2.4 m`이다.
- action: `[v_x, v_y, v_z, yaw_rate]` normalized command.
- reward: `touchdown`, 논문 reward의 거리/속도 요소에 착륙 안정성 shaping을 추가.
- 학습 success target: `settled`, 패드 안 + 낮은 높이 + 낮은 상대속도를 요구해 충돌성 착륙을 줄였다.
- 평가 success target: `landing`, 패드 안 + touchdown 높이 + 상대 수평/수직 속도 제한.
- platform speed scale: `1.60`, 기존 느린 설정보다 빠르게 조정.
- evaluation interval: Group 1/2는 2k step마다, ablation 재학습은 1k step마다 validation.

## 주요 결과

- Group 1 최고: {leader_text(summary, "group1")}
- Group 2 최고: {leader_text(summary, "group2")}
- Ablation 최고: {leader_text(summary, "ablation")}

{md_table(table)}

## 해석 포인트

1. velocity action으로 바꾸면 heuristic warm-start 없이도 pure RL 학습 신호가 살아난다. 이는 저수준 attitude/thrust action이 본 MuJoCo 환경에서 가장 큰 탐색 병목이었음을 의미한다.
2. Group 1은 seen trajectory라 SAC와 PRO가 모두 안정적으로 성공했고, SAC가 평균 최종거리에서 가장 작았다. 즉 단순 seen-task 착륙에서는 meta 구조가 항상 우세하다고 보기는 어렵다.
3. Group 2는 8개 train trajectory에서 학습한 뒤 4개 unseen trajectory로 평가했다. 여기서는 PRO가 success 100%와 가장 작은 평균 최종거리(0.193 m)를 보였으므로, task 변화가 있을 때 context/adaptation 구조가 유리하게 작동한 것으로 해석할 수 있다.
4. Ablation을 논문 Figure 8과 같은 135k budget으로 재학습한 결과, full PRO는 20-episode final evaluation에서 landing success와 paper-horizontal success를 모두 100%로 회복했다. 학습 로그 기준으로도 practical success 1.0은 약 31k step, paper-horizontal success 1.0과 mean distance 0.2m 미만은 약 80k step에서 먼저 나타나, encoder+adapter를 함께 둔 구조가 수렴 속도와 완성 착륙 안정성에 유리했다.
5. 다만 final mean distance만 보면 `PRO w/o adapter network`가 full PRO보다 약간 작다. 따라서 이 velocity-action 단순화 환경의 ablation 결론은 “full PRO가 모든 단일 지표에서 절대 우위”라기보다, “full PRO는 가장 빠르게 완성 기준에 도달하고 안정적인 100% 성공을 회복하며, adapter 제거 모델은 일부 정밀도 지표에서 경쟁적이다”로 정리하는 것이 타당하다.
6. 최종 성공률만 보지 않고 평균거리, 상대 수직속도, mean steps를 같이 본 이유는 GIF에서 보이던 충돌성 착륙을 정량적으로 걸러내기 위해서다.
"""
    (PACKAGE / "REPORT_KO.md").write_text(report, encoding="utf-8")
    html_body = markdown_to_html(report)
    (PACKAGE / "REPORT_KO.html").write_text(
        f"<!doctype html><html lang='ko'><head><meta charset='utf-8'><title>Velocity Integrated Report</title>"
        "<style>body{font-family:Arial,'Noto Sans KR',sans-serif;margin:32px;line-height:1.6;color:#111827}"
        "table{border-collapse:collapse;width:100%;font-size:13px}td,th{border:1px solid #ddd;padding:6px}th{background:#f3f4f6}"
        "pre{background:#f6f8fa;padding:12px;overflow:auto}</style></head><body>"
        f"{html_body}</body></html>",
        encoding="utf-8",
    )


def write_index(summary: pd.DataFrame) -> None:
    rows = []
    for group in ["group1", "group2", "ablation"]:
        frame = summary[summary["group"].eq(group)]
        if frame.empty:
            continue
        rows.append(
            "<tr>"
            f"<td>{group}</td>"
            f"<td>{html.escape(leader_text(summary, group))}</td>"
            "</tr>"
        )
    figure_cards = []
    for name in [
        "group1_training_return.png",
        "group1_evaluation_return.png",
        "group1_evaluation_success_rate.png",
        "group1_final_comparison.png",
        "group2_training_return.png",
        "group2_evaluation_return.png",
        "group2_evaluation_success_rate.png",
        "group2_final_comparison.png",
        "ablation_training_return.png",
        "ablation_evaluation_return.png",
        "ablation_evaluation_success_rate.png",
        "ablation_final_comparison.png",
    ]:
        if (FIGURES / name).exists():
            figure_cards.append(f"<section><h3>{html.escape(name)}</h3><img src='figures/{name}'></section>")
    trajectory_cards = []
    for path in sorted(FIGURES.glob("pro_*_trajectory_evidence.png")):
        trajectory_cards.append(f"<section><h3>{html.escape(path.stem)}</h3><img src='figures/{path.name}'></section>")
    trajectory_3d_cards = []
    for path in sorted(FIGURES.glob("pro_*_3d_points.png")):
        trajectory_3d_cards.append(f"<section><h3>{html.escape(path.stem)}</h3><img src='figures/{path.name}'></section>")
    video_cards = []
    for path in sorted(VIDEOS.glob("*.gif")):
        video_cards.append(f"<section><h3>{html.escape(path.stem)}</h3><img src='videos/{path.name}'></section>")
    html_text = f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>Velocity Action Final Benchmark</title>
<style>
body {{ margin:0; font-family: Arial, 'Noto Sans KR', sans-serif; background:#f7f8fb; color:#111827; }}
header {{ padding:32px 40px; background:#111827; color:white; }}
main {{ padding:28px 40px; }}
section {{ background:white; border:1px solid #e5e7eb; border-radius:8px; padding:18px; margin:16px 0; }}
img {{ max-width:100%; border:1px solid #e5e7eb; border-radius:6px; }}
table {{ border-collapse:collapse; width:100%; background:white; }}
td, th {{ border:1px solid #ddd; padding:8px; }}
th {{ background:#f3f4f6; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:16px; }}
.note {{ color:#374151; }}
a {{ color:#2563eb; }}
</style>
</head>
<body>
<header>
<h1>Velocity Action 기반 UAV 이동 플랫폼 착륙 최종 실험</h1>
<p>G1 / G2 / Ablation 구조는 논문을 따르고, action interface만 고수준 velocity command로 변경한 pure RL 비교 결과.</p>
</header>
<main>
<section>
<h2>30초 요약</h2>
<table><tr><th>Experiment</th><th>Best result</th></tr>{''.join(rows)}</table>
<p class="note">학습에는 heuristic warm-start, BC, residual controller를 사용하지 않았다. 평가는 landing-zone + 상대속도 조건으로 충돌성 착륙을 줄여 판정했다.</p>
<p class="note">핵심 해석: Group2 unseen 평가에서는 PRO가 가장 낮은 평균거리로 가장 좋았고, 135k ablation 재학습에서는 full PRO가 landing success와 paper-horizontal success를 모두 100%로 회복했다. 다만 final mean distance는 PRO w/o adapter network가 더 낮아, 결론은 "PRO가 일반화와 완성 착륙 안정성에는 가장 설득력 있지만, velocity-action 단순화에서는 adapter 제거 모델도 정밀도 지표에서 경쟁적"이라고 정리한다.</p>
<p class="note">최종 trajectory는 모두 PRO 모델 기준이다. 저장된 rollout CSV에서 초기 UAV world z는 2.5m, 플랫폼 z는 0.1m, 플랫폼 대비 상대 높이는 2.4m로 확인된다. `td3_extended_*` 그림은 이전 benchmark 산출물이며 이 최종 HTML에는 포함하지 않았다.</p>
<p><a href="REPORT_KO.html">한글 보고서 열기</a> · <a href="VELOCITY_INTEGRATED_FINAL_RESULTS.xlsx">Excel 결과</a></p>
</section>
<section>
<h2>Learning Curves and Final Comparisons</h2>
<div class="grid">{''.join(figure_cards)}</div>
</section>
<section>
<h2>PRO 3D Trajectories: Platform Points + UAV Path</h2>
<div class="grid">{''.join(trajectory_3d_cards)}</div>
</section>
<section>
<h2>PRO Trajectory Evidence: XY / Relative XY / Distance</h2>
<div class="grid">{''.join(trajectory_cards)}</div>
</section>
<section>
<h2>Success Rollout GIFs</h2>
<div class="grid">{''.join(video_cards)}</div>
</section>
</main>
</body></html>"""
    (PACKAGE / "index.html").write_text(html_text, encoding="utf-8")


def zip_package() -> None:
    zip_path = RUN / "velocity_integrated_final_package.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in PACKAGE.rglob("*"):
            zf.write(path, path.relative_to(PACKAGE.parent))


def main() -> None:
    ensure_dirs()
    learning = pd.concat([collect_learning(group) for group in ["group1", "group2", "ablation"]], ignore_index=True)
    training = pd.concat([collect_training(group) for group in ["group1", "group2", "ablation"]], ignore_index=True)
    summaries = []
    by_tasks = []
    for group in ["group1", "group2", "ablation"]:
        summary, by_task = collect_evaluations(group)
        if not summary.empty:
            summaries.append(summary)
        if not by_task.empty:
            by_tasks.append(by_task)
    summary = pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()
    by_task = pd.concat(by_tasks, ignore_index=True) if by_tasks else pd.DataFrame()
    write_data(summary, by_task, learning, training)
    for group in ["group1", "group2", "ablation"]:
        plot_training_return(training, group)
        plot_learning_line(learning, group, "mean_return", "evaluation return", f"{group}_evaluation_return.png")
        plot_learning_line(learning, group, "success_rate", "landing success rate in evaluation", f"{group}_evaluation_success_rate.png")
        plot_final_bars(summary, group)
    copy_and_plot_rollouts()
    write_report(summary)
    write_index(summary)
    manifest = {
        "artifact": "velocity_integrated_final",
        "package": str(PACKAGE),
        "zip": str(RUN / "velocity_integrated_final_package.zip"),
        "notes": "Pure RL, velocity action, no heuristic warm-start/BC/residual controller.",
    }
    (PACKAGE / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    zip_package()
    print(f"package={PACKAGE}")
    print(f"zip={RUN / 'velocity_integrated_final_package.zip'}")


if __name__ == "__main__":
    main()
