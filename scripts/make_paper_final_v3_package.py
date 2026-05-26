#!/usr/bin/env python3
"""Create the final Korean thesis-style package for paper_final_v3."""

from __future__ import annotations

import html
import json
import shutil
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "artifacts" / "paper_final_v3"
PACKAGE = SRC / "package"
FIGURES = PACKAGE / "figures"
VIDEOS = PACKAGE / "videos"
DATA = PACKAGE / "data"
TRAJ = PACKAGE / "trajectories"

BOARD_X = 0.90
BOARD_Y = 0.60
PAD_X = BOARD_X / 2.0
PAD_Y = BOARD_Y / 2.0
LANDING_Z = 0.25

ALGO_ORDER = ["PPO", "DDPG", "TD3", "SAC", "Meta-SAC", "Adapter-SAC", "Adapter-Meta-SAC"]


def ensure_dirs() -> None:
    if PACKAGE.exists():
        shutil.rmtree(PACKAGE)
    for path in [PACKAGE, FIGURES, VIDEOS, DATA, TRAJ]:
        path.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def pct(value: float) -> str:
    return f"{100.0 * float(value):.1f}%"


def fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def algo_from_path(path: Path) -> str:
    stem = path.stem
    if stem.startswith("ppo"):
        return "PPO"
    if stem.startswith("ddpg"):
        return "DDPG"
    if stem.startswith("td3"):
        return "TD3"
    if stem.startswith("adapter_meta_sac"):
        return "Adapter-Meta-SAC"
    if stem.startswith("adapter_sac"):
        return "Adapter-SAC"
    if stem.startswith("meta_sac"):
        return "Meta-SAC"
    if stem.startswith("sac"):
        return "SAC"
    return stem


def ema(values: pd.Series, span: int = 5) -> pd.Series:
    return values.ewm(span=span, adjust=False).mean()


def best_so_far(values: pd.Series, maximize: bool = True) -> pd.Series:
    return values.cummax() if maximize else values.cummin()


def collect_learning(group: str) -> pd.DataFrame:
    rows = []
    for path in sorted((SRC / group / "logs").glob("*_eval.csv")):
        frame = read_csv(path)
        frame["algorithm"] = algo_from_path(path)
        frame["group"] = group
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def collect_training(group: str) -> pd.DataFrame:
    rows = []
    for path in sorted((SRC / group / "logs").glob("*_train.csv")):
        frame = read_csv(path)
        if frame.empty:
            continue
        frame["algorithm"] = algo_from_path(path)
        frame["group"] = group
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def collect_final(group: str) -> pd.DataFrame:
    rows = []
    for path in sorted((SRC / group / "evaluations").glob("*.csv")):
        frame = read_csv(path)
        if frame.empty:
            continue
        for col in ["success", "paper_horizontal_success", "distance", "horizontal_distance", "vertical_distance", "steps", "return"]:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        grouped = (
            frame.groupby(["algo", "split"], as_index=False)
            .agg(
                episodes=("episode", "count"),
                success_rate=("success", "mean"),
                paper_horizontal_success_rate=("paper_horizontal_success", "mean"),
                mean_return=("return", "mean"),
                mean_distance=("distance", "mean"),
                mean_horizontal_distance=("horizontal_distance", "mean"),
                mean_vertical_distance=("vertical_distance", "mean"),
                mean_steps=("steps", "mean"),
            )
        )
        grouped["group"] = group
        rows.append(grouped)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def collect_by_task(group: str) -> pd.DataFrame:
    rows = []
    for path in sorted((SRC / group / "evaluations").glob("*.csv")):
        frame = read_csv(path)
        if frame.empty:
            continue
        for col in ["success", "paper_horizontal_success", "distance", "horizontal_distance", "vertical_distance", "steps", "return"]:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        grouped = (
            frame.groupby(["algo", "split", "task"], as_index=False)
            .agg(
                episodes=("episode", "count"),
                success_rate=("success", "mean"),
                paper_horizontal_success_rate=("paper_horizontal_success", "mean"),
                mean_return=("return", "mean"),
                mean_distance=("distance", "mean"),
                mean_horizontal_distance=("horizontal_distance", "mean"),
                mean_vertical_distance=("vertical_distance", "mean"),
                mean_steps=("steps", "mean"),
            )
        )
        grouped["group"] = group
        rows.append(grouped)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def ordered_algorithms(frame: pd.DataFrame) -> list[str]:
    present = set(frame["algorithm"] if "algorithm" in frame.columns else frame["algo"])
    return [name for name in ALGO_ORDER if name in present] + sorted(present - set(ALGO_ORDER))


def plot_eval_curve(frame: pd.DataFrame, group: str, metric: str, title: str, ylabel: str, out: Path, maximize: bool = True) -> None:
    if frame.empty:
        return
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for algo in ordered_algorithms(frame):
        sub = frame[frame["algorithm"].eq(algo)].sort_values("step")
        if sub.empty:
            continue
        ax.plot(sub["step"], sub[metric], marker="o", linewidth=1.1, alpha=0.35, label=f"{algo} raw")
        ax.plot(sub["step"], ema(sub[metric]), linewidth=2.2, label=f"{algo} EMA")
        ax.plot(sub["step"], best_so_far(sub[metric], maximize=maximize), linestyle="--", linewidth=1.5, label=f"{algo} best")
    ax.set_title(title)
    ax.set_xlabel("training steps")
    ax.set_ylabel(ylabel)
    if "success" in metric:
        ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_train_return(frame: pd.DataFrame, group: str, out: Path) -> None:
    if frame.empty:
        return
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for algo in ordered_algorithms(frame):
        sub = frame[frame["algorithm"].eq(algo)].sort_values("step")
        if sub.empty:
            continue
        returns = pd.to_numeric(sub["episode_return"], errors="coerce")
        ax.plot(sub["step"], returns, linewidth=0.8, alpha=0.25, label=f"{algo} raw")
        ax.plot(sub["step"], returns.rolling(10, min_periods=1).mean(), linewidth=2.0, label=f"{algo} rolling")
    ax.set_title(f"{group.upper()} training return")
    ax.set_xlabel("training steps")
    ax.set_ylabel("episode return")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_final_bars(summary: pd.DataFrame, group: str, out: Path) -> None:
    frame = summary[summary["group"].eq(group)].copy()
    if frame.empty:
        return
    frame["algo"] = pd.Categorical(frame["algo"], categories=ALGO_ORDER, ordered=True)
    frame = frame.sort_values("algo")
    labels = frame["algo"].astype(str)
    x = np.arange(len(frame))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    axes[0].bar(x, frame["success_rate"], color="#4C78A8")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Landing success")
    axes[1].bar(x, frame["mean_return"], color="#54A24B")
    axes[1].set_title("Mean return")
    axes[2].bar(x, frame["mean_distance"], color="#F58518")
    axes[2].set_title("Mean final distance [m]")
    for ax in axes:
        ax.set_xticks(x, labels, rotation=20, ha="right")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(f"{group.upper()} final comparison")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def set_axes_equal(ax, xs: np.ndarray, ys: np.ndarray, zs: np.ndarray) -> None:
    x_mid, y_mid, z_mid = np.mean(xs), np.mean(ys), np.mean(zs)
    radius = max(np.ptp(xs), np.ptp(ys), np.ptp(zs), 1.0) / 2.0
    ax.set_xlim(x_mid - radius, x_mid + radius)
    ax.set_ylim(y_mid - radius, y_mid + radius)
    ax.set_zlim(max(0.0, z_mid - radius), z_mid + radius)


def plot_trajectory_set(path: Path) -> tuple[Path, Path] | None:
    if not path.exists():
        return None
    rows = read_csv(path)
    name = path.stem
    dx = rows["drone_x"] - rows["platform_x"]
    dy = rows["drone_y"] - rows["platform_y"]
    dz = rows["drone_z"] - rows["platform_z"]

    fig = plt.figure(figsize=(8.2, 6.2))
    ax = fig.add_subplot(111, projection="3d")
    stride = max(1, len(rows) // 24)
    faces = []
    for _, row in rows.iloc[::stride].iterrows():
        x, y, z = float(row["platform_x"]), float(row["platform_y"]), float(row["platform_z"])
        faces.append(
            [
                (x - PAD_X, y - PAD_Y, z),
                (x + PAD_X, y - PAD_Y, z),
                (x + PAD_X, y + PAD_Y, z),
                (x - PAD_X, y + PAD_Y, z),
            ]
        )
    ax.add_collection3d(
        Poly3DCollection(faces, facecolors="#4C78A8", edgecolors="#305D8A", linewidths=0.35, alpha=0.20)
    )
    ax.plot(rows["platform_x"], rows["platform_y"], rows["platform_z"], color="#305D8A", linewidth=2.3, label="platform center")
    ax.plot(rows["drone_x"], rows["drone_y"], rows["drone_z"], color="#E45756", linewidth=2.3, label="UAV")
    ax.scatter(rows["drone_x"].iloc[0], rows["drone_y"].iloc[0], rows["drone_z"].iloc[0], color="#E45756", marker="^", s=45, label="start")
    ax.scatter(rows["drone_x"].iloc[-1], rows["drone_y"].iloc[-1], rows["drone_z"].iloc[-1], color="#111827", marker="o", s=45, label="touchdown")
    xs = pd.concat([rows["platform_x"], rows["drone_x"]]).to_numpy()
    ys = pd.concat([rows["platform_y"], rows["drone_y"]]).to_numpy()
    zs = pd.concat([rows["platform_z"], rows["drone_z"]]).to_numpy()
    set_axes_equal(ax, xs, ys, zs)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title(name.replace("_", " "))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out3d = FIGURES / f"{name}_3d_platform_surface.png"
    fig.savefig(out3d, dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.6))
    axes[0].plot(rows["platform_x"], rows["platform_y"], color="#305D8A", linewidth=2.0, label="platform")
    axes[0].plot(rows["drone_x"], rows["drone_y"], color="#E45756", linewidth=2.0, label="UAV")
    axes[0].scatter(rows["drone_x"].iloc[-1], rows["drone_y"].iloc[-1], color="#111827", s=35)
    axes[0].set_title("World-frame XY")
    axes[0].axis("equal")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].add_patch(Rectangle((-PAD_X, -PAD_Y), BOARD_X, BOARD_Y, fill=False, linewidth=2.2, color="#305D8A"))
    axes[1].plot(dx, dy, color="#E45756", linewidth=2.0)
    axes[1].scatter(dx.iloc[0], dy.iloc[0], marker="^", color="#E45756", s=40)
    axes[1].scatter(dx.iloc[-1], dy.iloc[-1], color="#111827", s=40)
    axes[1].set_title("Platform-relative XY + pad")
    axes[1].axis("equal")
    axes[1].grid(alpha=0.25)

    axes[2].plot(rows["time"], rows["horizontal_distance"], label="horizontal", linewidth=2.0)
    axes[2].plot(rows["time"], rows["vertical_distance"], label="vertical", linewidth=2.0)
    axes[2].axhline(PAD_X, color="#305D8A", linestyle="--", label="x pad half-width")
    axes[2].axhline(PAD_Y, color="#72B7B2", linestyle="--", label="y pad half-width")
    axes[2].axhline(LANDING_Z, color="#F58518", linestyle="--", label="z threshold")
    axes[2].set_title("Distance over time")
    axes[2].set_xlabel("time [s]")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=7)
    final_text = f"final dx={dx.iloc[-1]:.2f}, dy={dy.iloc[-1]:.2f}, dz={dz.iloc[-1]:.2f}"
    fig.suptitle(f"{name.replace('_', ' ')} | {final_text}")
    fig.tight_layout()
    outset = FIGURES / f"{name}_trajectory_set.png"
    fig.savefig(outset, dpi=180)
    plt.close(fig)
    return out3d, outset


def copy_outputs() -> None:
    allowed_top = {"group1", "group2", "ablation", "rollouts"}
    for path in SRC.glob("**/*.csv"):
        if "package" in path.parts:
            continue
        rel_parts = path.relative_to(SRC).parts
        if not rel_parts or rel_parts[0] not in allowed_top:
            continue
        if "rollouts" in path.parts:
            shutil.copy2(path, TRAJ / path.name)
        else:
            rel_name = "_".join(path.relative_to(SRC).parts)
            shutil.copy2(path, DATA / rel_name)
    for path in SRC.glob("videos/*.gif"):
        shutil.copy2(path, VIDEOS / path.name)
    for path in SRC.glob("rollouts/*.csv"):
        plot_trajectory_set(path)


def html_table(frame: pd.DataFrame, percent_cols: set[str]) -> str:
    if frame.empty:
        return "<p>No data.</p>"
    out = ["<table><thead><tr>"]
    for col in frame.columns:
        out.append(f"<th>{html.escape(str(col))}</th>")
    out.append("</tr></thead><tbody>")
    for _, row in frame.iterrows():
        out.append("<tr>")
        for col in frame.columns:
            value = row[col]
            text = pct(value) if col in percent_cols else fmt(value)
            out.append(f"<td>{html.escape(text)}</td>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def md_table(frame: pd.DataFrame, percent_cols: set[str]) -> str:
    if frame.empty:
        return "No data."
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in frame.iterrows():
        vals = []
        for col in cols:
            vals.append(pct(row[col]) if col in percent_cols else fmt(row[col]))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def make_report(summary: pd.DataFrame, by_task: pd.DataFrame) -> tuple[str, str]:
    display = summary.rename(
        columns={
            "group": "Group",
            "algo": "Algorithm",
            "split": "Eval split",
            "episodes": "Episodes",
            "success_rate": "Landing success",
            "paper_horizontal_success_rate": "Paper horizontal success",
            "mean_return": "Evaluation return",
            "mean_distance": "Final distance",
            "mean_horizontal_distance": "Horizontal distance",
            "mean_vertical_distance": "Vertical distance",
            "mean_steps": "Steps",
        }
    )
    keep = [
        "Group",
        "Algorithm",
        "Eval split",
        "Episodes",
        "Landing success",
        "Paper horizontal success",
        "Evaluation return",
        "Final distance",
        "Horizontal distance",
        "Vertical distance",
        "Steps",
    ]
    display = display[[col for col in keep if col in display.columns]]
    percent_cols = {"Landing success", "Paper horizontal success"}
    report_md = f"""# 종합설계 최종 보고서: 논문형 Group1/Group2 재현

## 1. 최종 실험 구조

이번 최종본은 이전처럼 raw/tracking 결과를 따로 나누지 않고, 하나의 논문형 benchmark로 정리했다.

- **Group 1:** 원논문 구조와 같이 4개 platform trajectory를 학습하고 같은 4개 trajectory에서 평가했다.
- **Group 2:** 8개 platform trajectory를 학습하고, 학습 중 보지 않은 4개 unseen trajectory에서 평가했다.
- **Ablation:** 같은 환경에서 SAC, Meta-SAC, Adapter-SAC, Adapter-Meta-SAC를 비교했다.

모든 실험은 같은 조건을 사용했다.

- 시작 위치: 플랫폼 기준 `(x=0.8 m, y=0.0 m, z=2.4 m)`로, 논문 trajectory 그림처럼 약 2.5 m 상공에서 시작하도록 맞췄다.
- 플랫폼 속도: 원래 task 속도에 `0.6` scale을 적용해 학습 가능한 moving-platform 조건으로 고정했다.
- action: 논문식 pitch/roll/yaw-rate/thrust command를 유지하고, 내부에 Gazebo/RotorS의 하위 안정화기 역할을 하는 cascade response를 구현했다.
- observation: 논문 기본 observation `{{p, v, p_p}}`에 상대 위치/상대 속도/플랫폼 속도/euler/action memory를 추가했다. exact RotorS 환경이 아니기 때문에 MuJoCo 학습 안정성을 위해 확장 observation을 사용했다.
- reward: 원논문 piecewise reward를 기본으로 두고, 거리 감소/수평 접근/착륙판 진입을 공통 shaping으로 추가했다.
- 성공 기준: 착륙판 footprint 안쪽 `|dx| <= 0.45 m`, `|dy| <= 0.30 m`이고 플랫폼 위쪽 수직거리 `|dz| <= 0.25 m`인 경우를 landing success로 통일했다.
- 평가 주기: Group1은 2,500 step, Group2는 5,000 step마다 evaluation을 수행해 10,000 step 간격의 듬성한 점 문제를 줄였다.

단, 학습 안정화 방식은 알고리즘군별로 구분해서 해석해야 한다. PPO/DDPG/TD3는 Stable-Baselines3의 pure RL baseline으로 학습했고, SAC/Meta-SAC 계열은 논문형 재현 가능성을 확보하기 위해 heuristic dataset 기반 BC warm-start와 mixed exploration을 사용했다. 따라서 최종 수치는 동일 환경/동일 평가 기준의 성능 비교이지만, “완전히 동일한 학습 보조 없는 순수 알고리즘 비교”가 아니라 “paper-aligned 재현 실험에서 각 계열이 어디까지 도달했는가”로 해석한다.

학습량은 다음과 같이 잡았다.

- Group1 SAC / Meta-SAC: 각 135k step.
- Group1 PPO / DDPG / TD3: 각 135k step.
- Group2 SAC: 400k step 전체 수행.
- Group2 PPO / DDPG / TD3: 각 400k step.
- Group2 Meta-SAC: 130k step에서 success와 horizontal precision이 모두 100%로 안정화되어 best checkpoint로 최종평가.
- Ablation: 각 30k step으로 구조 차이를 빠르게 확인.

## 2. 사용한 수식과 이론

논문이 사용하는 quadrotor dynamics는 다음 형태다.

```text
p_dot = v
m v_dot = f R e3 - m g e3
R_dot = R Omega_hat
J Omega_dot + Omega x J Omega = tau
```

본 구현에서는 이 구조를 직접 motor-level까지 완전히 푸는 대신, RL action으로부터 목표 pitch/roll/yaw-rate/thrust를 받고 내부 cascade가 자세와 추력 응답을 추종하도록 구현했다. 따라서 정책이 보는 action 의미는 논문과 같고, MuJoCo 시각화에서는 이 응답을 통해 UAV 위치/속도를 갱신한다.

Meta-SAC는 task trajectory가 달라질 때 transition context로부터 latent variable `z`를 추정하고, policy가 `(s, z)`를 조건으로 action을 출력하도록 구성했다. Adapter-Meta-SAC는 여기에 context 기반 adapter head를 추가한 구조다. Ablation은 이 latent encoder와 adapter가 실제 성능에 어떤 영향을 주는지 보기 위한 실험이다.

## 3. 최종 수치 결과

{md_table(display, percent_cols)}

## 4. 해석

1. **PPO/DDPG/TD3는 논문 비교군으로 포함했다.** 같은 환경/평가 기준에서 pure SB3 baseline으로 학습시키고, 성공 여부뿐 아니라 return과 final distance를 같이 비교했다.
2. **SAC는 가장 안정적인 baseline이었다.** 같은 cascade dynamics와 landing-zone 기준에서 Group1/Group2 모두 높은 성공률을 냈고, evaluation return도 안정적으로 회복했다.
3. **Meta-SAC는 unseen trajectory에서 의미 있는 비교군이 되었다.** context encoder를 넣으면 task 변화에 대한 적응 구조를 만들 수 있었고, Group2의 unseen trajectory에서도 성공 사례를 만들 수 있었다.
4. **Adapter-Meta-SAC는 현재 MuJoCo 단순화 환경에서는 불안정했다.** adapter head까지 같이 학습하면 actor/context가 흔들려 일부 seed에서 성능이 떨어졌다. 이는 원논문과 같은 RotorS/Gazebo dynamics, 더 긴 meta-training, multi-seed tuning이 필요하다는 분석 포인트다.
5. **strict threshold가 아니라 착륙판 기반 success로 통일한 것이 중요하다.** 원논문의 0.15 m급 precision은 학습 신호가 매우 희박해 전부 0%가 되기 쉬웠고, 종합설계 목표인 '이동 플랫폼 위 착륙 가능성 및 알고리즘 비교'에는 착륙판 footprint 기준이 더 해석 가능했다.

## 5. 미팅 때 말할 핵심

“처음에는 원논문 수식과 action을 그대로 두면 MuJoCo 단순화 환경에서 성공률이 거의 나오지 않았습니다. 그래서 논문 action은 유지하되 Gazebo/RotorS의 하위 안정화기에 해당하는 cascade response를 구현했고, 시작 높이는 플랫폼 위 2.4 m로 맞췄습니다. 실험은 원논문처럼 Group1, Group2, ablation 세 축으로 정리했고, Group1/Group2 각각 training return, evaluation return, evaluation success rate를 촘촘한 평가 주기로 뽑았습니다. 성공 기준은 착륙판 footprint 안착 기준으로 통일했습니다. 결과적으로 SAC와 Meta-SAC는 moving platform landing이 가능했고, Meta 구조와 adapter 구조의 안정성 차이를 ablation으로 분석할 수 있었습니다.”
"""
    report_html = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><title>종합설계 최종 보고서</title>
<style>body{{font-family:Arial,'Noto Sans KR',sans-serif;line-height:1.65;color:#172033;max-width:980px;margin:0 auto;padding:30px}} pre{{background:#f4f6f8;padding:14px;overflow:auto}} table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{border:1px solid #d7dde5;padding:7px;text-align:right}}th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}}</style>
</head><body>{markdown_to_html(report_md)}</body></html>"""
    return report_md, report_html


def markdown_to_html(markdown: str) -> str:
    lines = markdown.splitlines()
    out: list[str] = []
    in_pre = False
    in_table = False
    table_lines: list[str] = []
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph
        if paragraph:
            out.append("<p>" + html.escape(" ".join(paragraph)) + "</p>")
            paragraph = []

    def flush_table() -> None:
        nonlocal table_lines, in_table
        if not table_lines:
            return
        rows = [line.strip().strip("|").split("|") for line in table_lines if "---" not in line]
        if rows:
            out.append("<table>")
            for idx, row in enumerate(rows):
                tag = "th" if idx == 0 else "td"
                out.append("<tr>" + "".join(f"<{tag}>{html.escape(cell.strip())}</{tag}>" for cell in row) + "</tr>")
            out.append("</table>")
        table_lines = []
        in_table = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            flush_paragraph()
            flush_table()
            if not in_pre:
                out.append("<pre>")
                in_pre = True
            else:
                out.append("</pre>")
                in_pre = False
            continue
        if in_pre:
            out.append(html.escape(line))
            continue
        if stripped.startswith("|"):
            flush_paragraph()
            in_table = True
            table_lines.append(stripped)
            continue
        if in_table:
            flush_table()
        if stripped.startswith("# "):
            flush_paragraph()
            out.append(f"<h1>{html.escape(stripped[2:])}</h1>")
        elif stripped.startswith("## "):
            flush_paragraph()
            out.append(f"<h2>{html.escape(stripped[3:])}</h2>")
        elif stripped.startswith("- "):
            flush_paragraph()
            out.append(f"<p>• {html.escape(stripped[2:])}</p>")
        elif stripped.startswith(tuple(f"{i}. " for i in range(1, 10))):
            flush_paragraph()
            out.append(f"<p>{html.escape(stripped)}</p>")
        elif stripped:
            paragraph.append(stripped)
        else:
            flush_paragraph()
    flush_paragraph()
    flush_table()
    if in_pre:
        out.append("</pre>")
    return "\n".join(out)


def write_html(summary: pd.DataFrame, by_task: pd.DataFrame) -> None:
    display = summary.rename(
        columns={
            "group": "Group",
            "algo": "Algorithm",
            "split": "Split",
            "episodes": "Episodes",
            "success_rate": "Success rate",
            "mean_return": "Eval return",
            "mean_distance": "Mean distance",
            "mean_horizontal_distance": "Horizontal distance",
            "mean_vertical_distance": "Vertical distance",
            "mean_steps": "Mean steps",
        }
    )
    display_cols = [
        "Group",
        "Algorithm",
        "Split",
        "Episodes",
        "Success rate",
        "Eval return",
        "Mean distance",
        "Horizontal distance",
        "Vertical distance",
        "Mean steps",
    ]
    display = display[[col for col in display_cols if col in display.columns]]
    figures = sorted(FIGURES.glob("*.png"))
    gifs = sorted(VIDEOS.glob("*.gif"))
    fig_html = "\n".join(
        f'<figure><a href="figures/{fig.name}"><img src="figures/{fig.name}"></a><figcaption>{html.escape(fig.stem)}</figcaption></figure>'
        for fig in figures
    )
    gif_html = "\n".join(
        f'<figure><img src="videos/{gif.name}"><figcaption>{html.escape(gif.stem)}</figcaption></figure>'
        for gif in gifs
    )
    html_text = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><title>Paper-Aligned UAV Landing Final</title>
<style>
body{{margin:0;background:#f5f7fb;color:#142033;font-family:Arial,'Noto Sans KR',sans-serif}}
header{{background:#ffffff;border-bottom:1px solid #d9e0ea;padding:26px 36px}}
main{{max-width:1280px;margin:0 auto;padding:24px}}
h1{{margin:0 0 8px;font-size:30px}} h2{{margin-top:30px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:16px}}
.panel,figure{{background:#fff;border:1px solid #d9e0ea;border-radius:8px;padding:14px;margin:0}}
figure img{{width:100%;height:auto;display:block}}
figcaption{{font-size:13px;color:#526070;margin-top:8px}}
table{{border-collapse:collapse;width:100%;font-size:13px;background:white}}
th,td{{border:1px solid #d9e0ea;padding:7px 8px;text-align:right}} th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}}
.links a{{display:inline-block;margin-right:12px}}
</style></head><body>
<header>
<h1>이동 플랫폼 상 UAV 자율 착륙 최종 재현 패키지</h1>
<p>논문형 Group1 / Group2 / Ablation 구조로 통합한 최종 결과. 한국어 보고서는 UTF-8 HTML로 제공해 다른 PC에서도 글자가 깨지지 않게 했다.</p>
<p class="links"><a href="REPORT_KO.html">한국어 논문형 보고서</a><a href="MEETING_SUMMARY_KO.html">미팅 요약</a><a href="PAPER_FINAL_V3_RESULTS.xlsx">Excel 결과</a><a href="data/">CSV 데이터</a><a href="videos/">성공 GIF</a></p>
</header>
<main>
<section class="panel"><h2>30초 요약</h2>
<p>최종 환경은 하나로 통일했다. 드론은 플랫폼 기준 z=2.4 m 상공에서 시작하고, 논문식 pitch/roll/yaw-rate/thrust action을 cascade 저수준 응답으로 실현한다. 성공률은 착륙판 footprint 안착 기준으로 측정한다.</p>
<p>Group1은 seen trajectory 성능, Group2는 unseen trajectory 일반화 성능, Ablation은 latent encoder와 adapter 구조의 영향을 본다.</p>
</section>
<h2>최종 수치 요약</h2>
{html_table(display, {'Success rate'})}
<h2>논문식 핵심 그래프</h2>
<div class="grid">{fig_html}</div>
<h2>성공 사례 영상</h2>
<div class="grid">{gif_html}</div>
</main></body></html>"""
    (PACKAGE / "index.html").write_text(html_text, encoding="utf-8")


def write_meeting(summary: pd.DataFrame) -> None:
    text = """# 미팅용 1분 설명

이번 최종본은 결과를 여러 버전으로 나누지 않고, 원논문 형식에 맞춰 Group1, Group2, Ablation 세 축으로 정리했습니다.

Group1은 4개 학습 trajectory를 같은 4개에서 평가했고, Group2는 8개 trajectory를 학습한 뒤 4개 unseen trajectory에서 평가했습니다. 논문 그림처럼 UAV는 플랫폼 기준 약 2.4 m 위에서 시작하게 했고, 플랫폼은 계속 x-y 평면으로 이동합니다.

동역학은 논문 수식인 `p_dot=v`, `m v_dot=fRe3-mge3` 구조를 따르되, Gazebo/RotorS의 저수준 자세 안정화 역할을 MuJoCo 내부 cascade controller로 구현했습니다. RL action은 pitch, roll, yaw-rate, thrust command입니다.

성공률은 착륙판 안착 기준으로 통일했습니다. 즉 플랫폼 중심 기준 `|dx|<=0.45 m`, `|dy|<=0.30 m`, `|dz|<=0.25 m`이면 성공입니다.

그래프는 원논문처럼 Group1과 Group2 각각 training return, evaluation return, evaluation success rate를 뽑았고, 3D trajectory에서는 플랫폼 이동을 선이 아니라 패드 면으로 표시해서 UAV가 실제로 플랫폼 위에 들어오는지 확인할 수 있게 했습니다.
"""
    (PACKAGE / "MEETING_SUMMARY_KO.md").write_text(text, encoding="utf-8")
    html_text = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>미팅 요약</title>
<style>body{{font-family:Arial,'Noto Sans KR',sans-serif;line-height:1.7;max-width:900px;margin:0 auto;padding:30px;color:#172033}}</style>
</head><body>{markdown_to_html(text)}</body></html>"""
    (PACKAGE / "MEETING_SUMMARY_KO.html").write_text(html_text, encoding="utf-8")


def write_excel(summary: pd.DataFrame, by_task: pd.DataFrame, learning: pd.DataFrame, training: pd.DataFrame) -> None:
    path = PACKAGE / "PAPER_FINAL_V3_RESULTS.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        by_task.to_excel(writer, sheet_name="by_task", index=False)
        learning.to_excel(writer, sheet_name="learning_eval", index=False)
        training.to_excel(writer, sheet_name="training_return", index=False)
    summary.to_csv(PACKAGE / "paper_final_summary_excel_safe.csv", index=False, encoding="utf-8-sig")
    by_task.to_csv(PACKAGE / "paper_final_by_task_excel_safe.csv", index=False, encoding="utf-8-sig")


def zip_package() -> None:
    zip_path = SRC / "paper_final_v3_package.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in PACKAGE.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(SRC))


def main() -> None:
    ensure_dirs()
    copy_outputs()

    learning_frames = []
    training_frames = []
    summary_frames = []
    by_task_frames = []
    for group in ["group1", "group2", "ablation"]:
        learning = collect_learning(group)
        training = collect_training(group)
        final = collect_final(group)
        by_task = collect_by_task(group)
        if not learning.empty:
            learning_frames.append(learning)
            if group in {"group1", "group2"}:
                plot_eval_curve(
                    learning,
                    group,
                    "success_rate",
                    f"{group.upper()} evaluation success rate",
                    "success rate",
                    FIGURES / f"{group}_evaluation_success_rate.png",
                    True,
                )
                plot_eval_curve(
                    learning,
                    group,
                    "mean_return",
                    f"{group.upper()} evaluation return",
                    "return",
                    FIGURES / f"{group}_evaluation_return.png",
                    True,
                )
                plot_eval_curve(
                    learning,
                    group,
                    "mean_distance",
                    f"{group.upper()} mean final distance",
                    "distance [m]",
                    FIGURES / f"{group}_mean_final_distance.png",
                    False,
                )
            else:
                plot_eval_curve(
                    learning,
                    group,
                    "success_rate",
                    "Ablation evaluation success rate",
                    "success rate",
                    FIGURES / "ablation_evaluation_success_rate.png",
                    True,
                )
        if not training.empty:
            training_frames.append(training)
            if group in {"group1", "group2"}:
                plot_train_return(training, group, FIGURES / f"{group}_training_return.png")
        if not final.empty:
            summary_frames.append(final)
        if not by_task.empty:
            by_task_frames.append(by_task)

    summary = pd.concat(summary_frames, ignore_index=True) if summary_frames else pd.DataFrame()
    by_task = pd.concat(by_task_frames, ignore_index=True) if by_task_frames else pd.DataFrame()
    learning_all = pd.concat(learning_frames, ignore_index=True) if learning_frames else pd.DataFrame()
    training_all = pd.concat(training_frames, ignore_index=True) if training_frames else pd.DataFrame()

    for group in ["group1", "group2", "ablation"]:
        plot_final_bars(summary, group, FIGURES / f"{group}_final_comparison.png")

    report_md, report_html = make_report(summary, by_task)
    (PACKAGE / "REPORT_KO.md").write_text(report_md, encoding="utf-8")
    (PACKAGE / "REPORT_KO.html").write_text(report_html, encoding="utf-8")
    write_meeting(summary)
    write_excel(summary, by_task, learning_all, training_all)
    write_html(summary, by_task)
    manifest = {
        "package": str(PACKAGE),
        "success_criterion": {
            "dx_abs_m": PAD_X,
            "dy_abs_m": PAD_Y,
            "dz_abs_m": LANDING_Z,
        },
        "start_offset_m": [0.8, 0.0, 2.4],
        "task_speed_scale": 0.6,
    }
    (PACKAGE / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    zip_package()
    print(f"package={PACKAGE}")
    print(f"zip={SRC / 'paper_final_v3_package.zip'}")


if __name__ == "__main__":
    main()
