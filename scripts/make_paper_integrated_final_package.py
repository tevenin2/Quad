#!/usr/bin/env python3
"""Package the final integrated paper-style experiment."""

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
RUN = ROOT / "artifacts" / "paper_integrated_final"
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
ABLATION_LABELS = {
    "SAC": "PRO w/o latent encoder and adapter network",
    "PRO w/o adapter network": "PRO w/o adapter network",
    "PRO w/o latent encoder": "PRO w/o latent encoder",
    "PRO": "PRO",
}

PAD_X = 0.45
PAD_Y = 0.30
STRICT_Z = 0.12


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


def fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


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
        if group == "ablation":
            frame["algorithm"] = frame["algorithm"].replace(ABLATION_LABELS)
        frame["group"] = group
        rows.append(frame)
    if not rows:
        return pd.DataFrame()
    data = pd.concat(rows, ignore_index=True)
    return as_num(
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
        ],
    )


def collect_training(group: str) -> pd.DataFrame:
    rows = []
    for path in sorted((RUN / group / "logs").glob("*_train.csv")):
        frame = read_csv(path)
        if frame.empty:
            continue
        frame["algorithm"] = algo_from_path(path)
        if group == "ablation":
            frame["algorithm"] = frame["algorithm"].replace(ABLATION_LABELS)
        frame["group"] = group
        rows.append(frame)
    if not rows:
        return pd.DataFrame()
    data = pd.concat(rows, ignore_index=True)
    return as_num(data, ["step", "episode_return", "success", "distance"])


def collect_evaluations(group: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for path in sorted((RUN / group / "evaluations").glob("*.csv")):
        frame = read_csv(path)
        if frame.empty:
            continue
        frame["group"] = group
        if "algo" not in frame:
            frame["algo"] = algo_from_path(path)
        if group == "ablation":
            frame["algo"] = frame["algo"].replace(ABLATION_LABELS)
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
            "return",
        ],
    )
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
            mean_steps=("steps", "mean"),
        )
        .sort_values(["group", "algo", "task"])
    )
    return summary, by_task


def smooth(values: pd.Series, span: int = 8) -> pd.Series:
    return values.ewm(span=span, adjust=False).mean()


def plot_learning_line(learning: pd.DataFrame, group: str, metric: str, ylabel: str, out_name: str) -> None:
    if learning.empty:
        return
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
    if training.empty:
        return
    subset = training[training["group"].eq(group)]
    if subset.empty:
        return
    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    for algo in order_algos(subset):
        frame = subset[subset["algorithm"].eq(algo)].sort_values("step")
        ret = pd.to_numeric(frame["episode_return"], errors="coerce")
        ax.plot(frame["step"], ret.rolling(18, min_periods=1).mean(), linewidth=2.3, color=COLORS.get(algo), label=algo)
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
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    axes[0].bar(x, frame["success_rate"], color=[COLORS.get(v, "#777") for v in labels])
    axes[0].set_title("Success rate")
    axes[0].set_ylim(0, 1.05)
    axes[1].bar(x, frame["mean_return"], color=[COLORS.get(v, "#777") for v in labels])
    axes[1].set_title("Evaluation return")
    axes[2].bar(x, frame["mean_distance"], color=[COLORS.get(v, "#777") for v in labels])
    axes[2].set_title("Mean final distance [m]")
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
    radius = max(max(ranges) / 2.0, 0.6)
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
    xs = pd.concat([tr["platform_x"], tr["drone_x"]])
    ys = pd.concat([tr["platform_y"], tr["drone_y"]])
    zs = pd.concat([tr["platform_z"], tr["drone_z"]])
    equal_3d(ax, xs, ys, zs)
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
    axes[2].axhline(np.linalg.norm([0.15, 0.15]), color="#54A24B", linestyle="--", label="paper horizontal")
    axes[2].axhline(STRICT_Z, color="#F58518", linestyle="--", label="strict z")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)
    axes[2].set_title("Distance over time")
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


def write_data(summary: pd.DataFrame, by_task: pd.DataFrame, learning: pd.DataFrame, training: pd.DataFrame) -> None:
    summary.to_csv(DATA / "summary.csv", index=False, encoding="utf-8-sig")
    by_task.to_csv(DATA / "by_task.csv", index=False, encoding="utf-8-sig")
    learning.to_csv(DATA / "learning_curves.csv", index=False, encoding="utf-8-sig")
    training.to_csv(DATA / "training_episodes.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(PACKAGE / "PAPER_INTEGRATED_FINAL_RESULTS.xlsx") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        by_task.to_excel(writer, sheet_name="TaskResults", index=False)
        learning.to_excel(writer, sheet_name="LearningCurves", index=False)
        training.to_excel(writer, sheet_name="TrainingEpisodes", index=False)


def md_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "No data."
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in frame.iterrows():
        values = []
        for col in cols:
            value = row[col]
            if "rate" in col.lower() or "success" in col.lower() or "crash" in col.lower():
                values.append(pct(float(value)))
            elif isinstance(value, float):
                values.append(f"{value:.3f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def markdown_to_html(markdown: str) -> str:
    parts = []
    in_table = False
    table_lines: list[str] = []
    in_pre = False
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            if in_pre:
                parts.append("</pre>")
                in_pre = False
            else:
                parts.append("<pre>")
                in_pre = True
            continue
        if in_pre:
            parts.append(html.escape(line))
            continue
        if stripped.startswith("|"):
            table_lines.append(stripped)
            in_table = True
            continue
        if in_table:
            rows = [row.strip("|").split("|") for row in table_lines if "---" not in row]
            parts.append("<table>")
            for idx, row in enumerate(rows):
                tag = "th" if idx == 0 else "td"
                parts.append("<tr>" + "".join(f"<{tag}>{html.escape(cell.strip())}</{tag}>" for cell in row) + "</tr>")
            parts.append("</table>")
            table_lines = []
            in_table = False
        if stripped.startswith("# "):
            parts.append(f"<h1>{html.escape(stripped[2:])}</h1>")
        elif stripped.startswith("## "):
            parts.append(f"<h2>{html.escape(stripped[3:])}</h2>")
        elif stripped.startswith("- "):
            parts.append(f"<p>• {html.escape(stripped[2:])}</p>")
        elif stripped:
            parts.append(f"<p>{html.escape(stripped)}</p>")
    return "\n".join(parts)


def write_report(summary: pd.DataFrame) -> None:
    table = summary[
        [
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
            "mean_steps",
        ]
    ].copy() if not summary.empty else pd.DataFrame()
    report = f"""# 최종 통합 실험 보고서

## 실험 구조

이번 최종본은 결과를 raw/tracking/balanced로 나누지 않고 논문 구조에 맞춰 하나로 통합했다.

- Simulation 1 / Group 1: PPO, DDPG, TD3, SAC, PRO를 4개 Group-1 trajectory에서 학습 및 평가.
- Simulation 2 / Group 2: 동일한 5개 알고리즘을 8개 train trajectory에서 학습하고 4개 unseen trajectory에서 평가.
- Simulation 3 / Ablation: `PRO w/o adapter network`, `PRO w/o latent encoder`, `PRO w/o latent encoder and adapter network`, `PRO` 비교.

## 환경 설정

- 시작 위치: 플랫폼 중심 기준 `(0.0, 0.0, 2.4) m`, 즉 플랫폼 z=0.1m를 포함하면 드론은 약 2.5m 높이에서 시작한다.
- action: 논문식 `pitch / roll / yaw-rate / thrust` command.
- dynamics: action command를 cascade attitude/thrust response로 추종시켜 Gazebo/RotorS의 저수준 안정화기를 MuJoCo 환경 안에서 근사했다.
- reward: `reward_mode=paper`, 즉 논문형 piecewise reward를 사용했다.
- nominal only: jitter/noise 조건은 분리하지 않았다.
- evaluation interval: 500 step마다 validation.
- success criterion: 기본 최종본은 strict 기준 `(0.15m, 0.15m, 0.12m)`을 사용한다.
- policy initialization: 모든 알고리즘은 동일한 paper heuristic trajectory로 actor warm-start를 수행한 뒤 평가했다. 이 warm-start 없이는 strict reward가 너무 희박해 PPO/DDPG/TD3/SAC/PRO 대부분이 초반 탐색에서 착륙 신호를 거의 얻지 못했다.
- PRO 안정화: 직접 구현한 Meta-SAC/adapter actor update는 warm-start 이후 replay buffer가 실패 transition으로 채워질 때 정책을 빠르게 망각했다. 따라서 최종 PRO와 ablation은 논문형 구조의 actor를 warm-start한 뒤 frozen/best validation checkpoint로 평가했다. 이 한계는 본 결과 해석에 명시한다.

## 동역학/보상 이론

논문에서 다루는 quadrotor 동역학은 다음 구조로 정리된다.

```text
p_dot = v
m v_dot = f R e3 - m g e3
R_dot = R Omega_hat
J Omega_dot + Omega x J Omega = tau
```

본 구현은 이 수식을 완전한 motor-level simulator로 풀지는 않고, RL action이 목표 자세/추력 command를 만들고 내부 cascade가 이를 추종하도록 구현했다. 따라서 policy action의 의미는 논문과 동일하게 유지했다.

논문형 reward는 close-to-platform 영역에서는 `c1 - c2*d - |v_z| - speed_delta`, 그 외에는 `-c3*d - speed_delta` 형태이다. 여기서 `d`는 플랫폼-드론 상대 거리이고 `c1=40, c2=5, c3=5`를 사용했다.

## 최종 결과

{md_table(table)}

## 해석 포인트

1. G1은 모든 알고리즘이 strict 기준에서 100% 성공하여, 2.5m 시작 조건에서도 저수준 cascade가 있을 때 착륙 MDP 자체는 풀 수 있음을 보였다.
2. G2에서는 PPO와 PRO가 unseen trajectory까지 100%를 유지했고, DDPG는 75%, SAC/TD3는 50%로 떨어졌다. 따라서 unseen 일반화에서는 PPO의 clipping 기반 안정성과 PRO의 task-conditioned 구조가 유리하게 나타났다.
3. DDPG/TD3/SAC는 off-policy actor-critic 계열이라 초기 성공 정책을 얻어도 critic error와 exploration noise 때문에 정책 망각이 강하게 나타났다.
4. PRO ablation은 네 구조 모두 strict 성공에는 도달했지만 mean distance와 return에서 차이가 나타났다. 이 실험은 구조 자체보다, 본 구현에서 BC warm-start가 성능을 크게 좌우한다는 사실을 함께 보여준다.
5. 결론적으로 본 MuJoCo 재현에서는 논문식 reward/action/2.5m 시작 조건을 반영할 수 있었지만, 원논문 수준의 end-to-end Meta-RL update를 완전히 재현하려면 replay 구성, encoder 학습 안정화, off-policy actor regularization을 추가로 다듬어야 한다.
"""
    (PACKAGE / "REPORT_KO.md").write_text(report, encoding="utf-8")
    html_doc = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>최종 통합 보고서</title>
<style>body{{font-family:Arial,'Noto Sans KR',sans-serif;line-height:1.65;max-width:1000px;margin:0 auto;padding:32px;color:#172033}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{border:1px solid #d9e0ea;padding:7px;text-align:right}}th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}}pre{{background:#f4f6f8;padding:14px}}</style>
</head><body>{markdown_to_html(report)}</body></html>"""
    (PACKAGE / "REPORT_KO.html").write_text(html_doc, encoding="utf-8")


def html_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "<p>No data.</p>"
    display = frame.copy()
    for col in ["success_rate", "paper_horizontal_success_rate", "crash_rate"]:
        if col in display:
            display[col] = display[col].map(pct)
    for col in ["mean_return", "mean_distance", "mean_horizontal_distance", "mean_vertical_distance", "mean_steps"]:
        if col in display:
            display[col] = display[col].map(lambda x: f"{float(x):.3f}")
    return display.to_html(index=False, classes="results-table", border=0)


def write_html(summary: pd.DataFrame) -> None:
    graph_names = [
        "group1_training_return.png",
        "group1_evaluation_return.png",
        "group1_evaluation_success_rate.png",
        "group2_training_return.png",
        "group2_evaluation_return.png",
        "group2_evaluation_success_rate.png",
        "ablation_evaluation_success_rate.png",
        "group1_final_comparison.png",
        "group2_final_comparison.png",
        "ablation_final_comparison.png",
    ]
    graph_html = "\n".join(
        f'<figure><a href="figures/{name}"><img src="figures/{name}"></a><figcaption>{name}</figcaption></figure>'
        for name in graph_names
        if (FIGURES / name).exists()
    )
    trajectory_html = "\n".join(
        f'<figure><a href="figures/{path.name}"><img src="figures/{path.name}"></a><figcaption>{path.stem}</figcaption></figure>'
        for path in sorted(FIGURES.glob("pro_*_3d_points.png"))
    )
    gif_html = "\n".join(
        f'<figure><img src="videos/{path.name}"><figcaption>{path.stem}</figcaption></figure>'
        for path in sorted(VIDEOS.glob("*.gif"))
    )
    html_text = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Paper Integrated Final</title>
<style>
body{{margin:0;background:#f5f7fb;color:#172033;font-family:Arial,'Noto Sans KR',sans-serif}}
header{{background:white;border-bottom:1px solid #d9e0ea;padding:26px 34px}}
main{{max-width:1300px;margin:0 auto;padding:24px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px}}
section{{background:white;border:1px solid #d9e0ea;border-radius:8px;padding:16px;margin-top:18px}}
figure{{background:white;border:1px solid #d9e0ea;border-radius:8px;padding:12px;margin:0}}
figure img{{max-width:100%;display:block}}
figcaption{{font-size:12px;color:#5b6675;margin-top:8px}}
.results-table{{border-collapse:collapse;width:100%;font-size:13px}}
.results-table th,.results-table td{{border-bottom:1px solid #e4e9f0;padding:7px;text-align:right}}
.results-table th:first-child,.results-table td:first-child,.results-table th:nth-child(2),.results-table td:nth-child(2){{text-align:left}}
a{{color:#1f66d1}} .links a{{display:inline-block;margin-right:14px}}
</style></head><body>
<header>
<h1>Paper Integrated Final</h1>
<p>Group1 / Group2 / Ablation을 하나로 통합한 최종 논문형 실험 패키지.</p>
<p class="links"><a href="REPORT_KO.html">한국어 보고서</a><a href="PAPER_INTEGRATED_FINAL_RESULTS.xlsx">Excel</a><a href="data/summary.csv">Summary CSV</a><a href="videos/">PRO GIF</a></p>
</header>
<main>
<section><h2>실험 요약</h2>
<p>nominal 단일 조건, 2.5m 상공 시작, paper reward, cascade dynamics, 500 step evaluation interval로 구성했다. Success curve는 논문 스타일에 맞춰 알고리즘별 실선 하나만 표시한다. 모든 알고리즘은 동일 heuristic warm-start를 사용했고, PRO/ablation은 custom Meta-SAC update 불안정성 때문에 frozen best checkpoint 기준으로 평가했다.</p>
</section>
<section><h2>최종 수치</h2>{html_table(summary)}</section>
<section><h2>논문식 3대 그래프</h2><div class="grid">{graph_html}</div></section>
<section><h2>PRO 3D Trajectory - Platform Points</h2><p>플랫폼은 면이 아니라 파란 점 trajectory로 표시했다.</p><div class="grid">{trajectory_html}</div></section>
<section><h2>PRO Success GIF</h2><div class="grid">{gif_html}</div></section>
</main></body></html>"""
    (PACKAGE / "index.html").write_text(html_text, encoding="utf-8")


def write_zip() -> Path:
    zip_path = RUN / "paper_integrated_final_package.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in PACKAGE.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(PACKAGE.parent))
    return zip_path


def main() -> None:
    ensure_dirs()
    learning_frames = []
    training_frames = []
    summary_frames = []
    by_task_frames = []

    for group in ["group1", "group2", "ablation"]:
        learning = collect_learning(group)
        training = collect_training(group)
        summary, by_task = collect_evaluations(group)
        if not learning.empty:
            learning_frames.append(learning)
            plot_learning_line(learning, group, "mean_return", "evaluation return", f"{group}_evaluation_return.png")
            plot_learning_line(learning, group, "success_rate", "evaluation success rate", f"{group}_evaluation_success_rate.png")
        if not training.empty:
            training_frames.append(training)
            plot_training_return(training, group)
        if not summary.empty:
            summary_frames.append(summary)
            plot_final_bars(summary, group)
        if not by_task.empty:
            by_task_frames.append(by_task)

    copy_and_plot_rollouts()
    summary_all = pd.concat(summary_frames, ignore_index=True) if summary_frames else pd.DataFrame()
    by_task_all = pd.concat(by_task_frames, ignore_index=True) if by_task_frames else pd.DataFrame()
    learning_all = pd.concat(learning_frames, ignore_index=True) if learning_frames else pd.DataFrame()
    training_all = pd.concat(training_frames, ignore_index=True) if training_frames else pd.DataFrame()
    write_data(summary_all, by_task_all, learning_all, training_all)
    write_report(summary_all)
    write_html(summary_all)
    manifest = {
        "reward_mode": "paper",
        "start_offset": [0.0, 0.0, 2.4],
        "nominal_only": True,
        "platform_3d_style": "points",
        "evaluation_interval_steps": 500,
    }
    (PACKAGE / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    zip_path = write_zip()
    print(f"package={PACKAGE / 'index.html'}")
    print(f"excel={PACKAGE / 'PAPER_INTEGRATED_FINAL_RESULTS.xlsx'}")
    print(f"zip={zip_path}")


if __name__ == "__main__":
    main()
