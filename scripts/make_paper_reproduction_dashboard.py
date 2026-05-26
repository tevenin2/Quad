#!/usr/bin/env python3
"""Build the final paper-reproduction dashboard package."""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path
import sys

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
from meta_landing.trajectories import summarize_tasks, tasks_by_split


ARTIFACT = ROOT / "artifacts" / "paper_reproduction_v2"
PACKAGE = ARTIFACT / "package"
FIGURES = PACKAGE / "figures"
VIDEOS = PACKAGE / "videos"
TRAJECTORIES = PACKAGE / "trajectories"

ALG_LABELS = {
    "ppo": "PPO",
    "ddpg": "DDPG",
    "td3": "TD3",
    "sac": "SAC",
    "meta_sac": "Meta-SAC",
    "adapter_meta_sac": "Pro",
    "Adapter-Meta-SAC": "Pro",
}
ALG_ORDER = ["PPO", "DDPG", "TD3", "SAC", "Meta-SAC", "Pro"]
COLORS = {
    "PPO": "#54A24B",
    "DDPG": "#4C78A8",
    "TD3": "#F58518",
    "SAC": "#E45756",
    "Meta-SAC": "#72B7B2",
    "Pro": "#D65FCA",
}


def ensure_dirs() -> None:
    for path in [PACKAGE, FIGURES, VIDEOS, TRAJECTORIES]:
        path.mkdir(parents=True, exist_ok=True)


def algo_from_path(path: Path) -> str:
    name = path.name
    for key, label in ALG_LABELS.items():
        if name.startswith(key):
            return label
    if "adapter_meta_sac" in name:
        return "Pro"
    if "meta_sac" in name:
        return "Meta-SAC"
    return name.split("_")[0].upper()


def group_from_path(path: Path) -> str:
    return "Group 1" if "group1" in path.parts else "Group 2"


def smooth(values: pd.Series, alpha: float = 0.25) -> pd.Series:
    return values.ewm(alpha=alpha, adjust=False).mean()


def ordered(frame: pd.DataFrame) -> pd.DataFrame:
    order = {algo: i for i, algo in enumerate(ALG_ORDER)}
    return frame.assign(_order=frame["algo"].map(order).fillna(99)).sort_values(["_order", "algo"]).drop(columns="_order")


def load_learning() -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for path in sorted(ARTIFACT.glob("group*/logs/*_eval.csv")):
        if path.stat().st_size == 0:
            continue
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        frame["algo"] = algo_from_path(path)
        frame["group"] = group_from_path(path)
        if "paper_horizontal_success_rate" not in frame.columns:
            frame["paper_horizontal_success_rate"] = frame["success_rate"]
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def load_training() -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for path in sorted(ARTIFACT.glob("group*/logs/*_train.csv")):
        if path.stat().st_size == 0:
            continue
        frame = pd.read_csv(path)
        if frame.empty or "episode_return" not in frame.columns:
            continue
        frame["algo"] = algo_from_path(path)
        frame["group"] = group_from_path(path)
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def load_evaluations() -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for path in sorted(ARTIFACT.glob("group*/evaluations/*.csv")):
        if path.stat().st_size == 0:
            continue
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        frame["group"] = group_from_path(path)
        frame["algo"] = frame["algo"].map(lambda value: ALG_LABELS.get(str(value), str(value)))
        if "paper_horizontal_success" not in frame.columns:
            threshold = float(np.linalg.norm(PAPER_PARAMS.close_threshold[:2]))
            frame["paper_horizontal_success"] = (pd.to_numeric(frame["horizontal_distance"]) <= threshold).astype(int)
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def write_task_definition() -> pd.DataFrame:
    train = pd.DataFrame(summarize_tasks(tasks_by_split("train")))
    test = pd.DataFrame(summarize_tasks(tasks_by_split("test")))
    train["used_in_group1_train"] = train["paper_group"].eq(1)
    train["used_in_group2_train"] = True
    test["used_in_group1_train"] = False
    test["used_in_group2_train"] = False
    tasks = pd.concat([train, test], ignore_index=True)
    tasks.to_csv(PACKAGE / "task_definition.csv", index=False)
    return tasks


def plot_learning_curve(learning: pd.DataFrame, group: str, metric: str, ylabel: str, title: str, out: Path) -> None:
    frame = learning[learning["group"] == group].copy()
    if frame.empty or metric not in frame.columns:
        return
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for algo, part in ordered(frame).groupby("algo", sort=False):
        part = part.sort_values("step")
        color = COLORS.get(str(algo), None)
        ax.plot(part["step"], part[metric], marker="o", linestyle=":", alpha=0.45, color=color, label=f"{algo} raw")
        ax.plot(part["step"], smooth(part[metric]), linewidth=2.2, color=color, label=f"{algo} EMA")
        if metric.endswith("success_rate") or metric == "paper_horizontal_success_rate":
            ax.plot(part["step"], part[metric].cummax(), linewidth=1.6, alpha=0.75, color=color, linestyle="--")
    ax.set_title(title)
    ax.set_xlabel("training steps")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_training_return(training: pd.DataFrame, group: str, out: Path) -> None:
    frame = training[training["group"] == group].copy()
    if frame.empty:
        return
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for algo, part in ordered(frame).groupby("algo", sort=False):
        part = part.sort_values("step")
        window = max(8, min(40, len(part) // 8 or 8))
        values = part["episode_return"].rolling(window=window, min_periods=1).mean()
        ax.plot(part["step"], values, linewidth=2.0, color=COLORS.get(str(algo)), label=f"{algo}")
    ax.set_title(f"{group} Training Return")
    ax.set_xlabel("training steps")
    ax.set_ylabel("episode return, rolling mean")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def summarize_evaluations(evaluations: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if evaluations.empty:
        return pd.DataFrame(), pd.DataFrame()
    numeric_cols = [
        "success",
        "paper_horizontal_success",
        "collision",
        "steps",
        "distance",
        "horizontal_distance",
        "vertical_distance",
        "return",
    ]
    for col in numeric_cols:
        if col in evaluations.columns:
            evaluations[col] = pd.to_numeric(evaluations[col], errors="coerce")
    summary = (
        evaluations.groupby(["group", "algo"], as_index=False)
        .agg(
            episodes=("episode", "count"),
            strict_success_rate=("success", "mean"),
            paper_success_rate=("paper_horizontal_success", "mean"),
            mean_return=("return", "mean"),
            mean_distance=("distance", "mean"),
            mean_horizontal_distance=("horizontal_distance", "mean"),
            mean_vertical_distance=("vertical_distance", "mean"),
            mean_steps=("steps", "mean"),
            collision_rate=("collision", "mean"),
        )
    )
    by_task = (
        evaluations.groupby(["group", "algo", "task"], as_index=False)
        .agg(
            episodes=("episode", "count"),
            strict_success_rate=("success", "mean"),
            paper_success_rate=("paper_horizontal_success", "mean"),
            mean_return=("return", "mean"),
            mean_distance=("distance", "mean"),
            mean_horizontal_distance=("horizontal_distance", "mean"),
            mean_vertical_distance=("vertical_distance", "mean"),
            mean_steps=("steps", "mean"),
        )
    )
    return ordered(summary), ordered(by_task)


def plot_final_bars(summary: pd.DataFrame, group: str, out: Path) -> None:
    frame = ordered(summary[summary["group"] == group].copy())
    if frame.empty:
        return
    metrics = [
        ("paper_success_rate", "Paper-style success"),
        ("strict_success_rate", "Strict success"),
        ("mean_distance", "Mean distance [m]"),
        ("mean_return", "Mean return"),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(16, 4.6))
    for ax, (metric, title) in zip(axes, metrics):
        ax.bar(frame["algo"], frame[metric], color=[COLORS.get(algo, "#777777") for algo in frame["algo"]])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.25)
        if metric.endswith("success_rate"):
            ax.set_ylim(0, 1.0)
    fig.suptitle(f"{group} Final Evaluation")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def copy_media() -> None:
    for source in ARTIFACT.glob("group*/videos/*.gif"):
        shutil.copy2(source, VIDEOS / source.name)
    for source in ARTIFACT.glob("group*/rollouts/*.csv"):
        shutil.copy2(source, TRAJECTORIES / source.name)


def platform_faces(rows: pd.DataFrame, stride: int) -> list[list[tuple[float, float, float]]]:
    board_x, board_y, _ = PAPER_PARAMS.landing_board_size
    faces = []
    for _, row in rows.iloc[::stride].iterrows():
        x, y, z = float(row["platform_x"]), float(row["platform_y"]), float(row["platform_z"])
        faces.append(
            [
                (x - board_x / 2.0, y - board_y / 2.0, z),
                (x + board_x / 2.0, y - board_y / 2.0, z),
                (x + board_x / 2.0, y + board_y / 2.0, z),
                (x - board_x / 2.0, y + board_y / 2.0, z),
            ]
        )
    return faces


def plot_trajectory_from_csv(path: Path, title: str) -> tuple[Path, Path]:
    rows = pd.read_csv(path)
    rows = rows.apply(pd.to_numeric, errors="ignore")
    base = FIGURES / path.with_suffix("").name
    set_out = base.with_name(base.name + "_paperstyle_set.png")
    view3d_out = base.with_name(base.name + "_3d_surface.png")
    board_x, board_y, _ = PAPER_PARAMS.landing_board_size
    dx = rows["drone_x"] - rows["platform_x"]
    dy = rows["drone_y"] - rows["platform_y"]

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
    axes[0].plot(rows["platform_x"], rows["platform_y"], color="#4C78A8", linewidth=2.2, label="platform center")
    axes[0].plot(rows["drone_x"], rows["drone_y"], color="#E45756", linewidth=2.2, label="UAV")
    axes[0].scatter(rows["platform_x"].iloc[-1], rows["platform_y"].iloc[-1], color="#4C78A8", s=42)
    axes[0].scatter(rows["drone_x"].iloc[-1], rows["drone_y"].iloc[-1], color="#E45756", s=42)
    axes[0].set_title("World-frame XY")
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].add_patch(Rectangle((-board_x / 2, -board_y / 2), board_x, board_y, fill=False, linewidth=2.0))
    axes[1].plot(dx, dy, color="#E45756", linewidth=2.2, label="UAV relative path")
    axes[1].scatter(dx.iloc[0], dy.iloc[0], color="#888888", s=30, label="start")
    axes[1].scatter(dx.iloc[-1], dy.iloc[-1], color="#E45756", s=45, label="touchdown/final")
    axes[1].axhline(0, color="black", linewidth=0.7, alpha=0.4)
    axes[1].axvline(0, color="black", linewidth=0.7, alpha=0.4)
    axes[1].set_title("Platform-relative XY + pad")
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    axes[2].plot(rows["time"], rows["horizontal_distance"], color="#54A24B", linewidth=2.2, label="horizontal")
    if "vertical_distance" in rows.columns:
        axes[2].plot(rows["time"], rows["vertical_distance"], color="#F58518", linewidth=2.2, label="vertical")
    axes[2].axhline(float(np.linalg.norm(PAPER_PARAMS.close_threshold[:2])), color="#54A24B", linestyle="--", label="paper horizontal th.")
    axes[2].axhline(PAPER_PARAMS.close_threshold[2], color="#F58518", linestyle="--", label="strict z th.")
    axes[2].set_title("Distance over time")
    axes[2].set_xlabel("time [s]")
    axes[2].set_ylabel("distance [m]")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(set_out, dpi=180)
    plt.close(fig)

    fig = plt.figure(figsize=(7.5, 5.7))
    ax = fig.add_subplot(111, projection="3d")
    stride = max(1, len(rows) // 18)
    faces = platform_faces(rows, stride)
    if faces:
        ax.add_collection3d(Poly3DCollection(faces, facecolors="#4C78A8", edgecolors="#4C78A8", alpha=0.18))
    ax.plot(rows["platform_x"], rows["platform_y"], rows["platform_z"], color="#4C78A8", linewidth=2.0, label="platform center")
    ax.plot(rows["drone_x"], rows["drone_y"], rows["drone_z"], color="#E45756", linewidth=2.0, label="UAV")
    ax.scatter(rows["drone_x"].iloc[-1], rows["drone_y"].iloc[-1], rows["drone_z"].iloc[-1], color="#E45756", s=45)
    ax.set_title(title)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(view3d_out, dpi=180)
    plt.close(fig)
    return set_out, view3d_out


def write_report(
    learning: pd.DataFrame,
    training: pd.DataFrame,
    summary: pd.DataFrame,
    by_task: pd.DataFrame,
    tasks: pd.DataFrame,
    trajectory_figures: list[tuple[Path, Path]],
) -> None:
    params = {
        "mass": PAPER_PARAMS.mass,
        "gravity": PAPER_PARAMS.gravity,
        "inertia": PAPER_PARAMS.inertia,
        "pitch/roll/yaw_limit": "[-pi/12, pi/12]",
        "thrust": (PAPER_PARAMS.thrust_min, PAPER_PARAMS.thrust_max),
        "threshold": PAPER_PARAMS.close_threshold,
        "reward_c": (PAPER_PARAMS.reward_c1, PAPER_PARAMS.reward_c2, PAPER_PARAMS.reward_c3),
        "discount": PAPER_PARAMS.discount,
        "latent_dim": PAPER_PARAMS.latent_dim,
        "board": PAPER_PARAMS.landing_board_size,
    }
    summary_html = summary.to_html(index=False, float_format=lambda value: f"{value:.3f}") if not summary.empty else "<p>No final evaluation yet.</p>"
    task_html = tasks.to_html(index=False) if not tasks.empty else ""
    by_task_html = by_task.to_html(index=False, float_format=lambda value: f"{value:.3f}") if not by_task.empty else "<p>No task-level table yet.</p>"
    figure_tags = []
    for path in sorted(FIGURES.glob("*.png")):
        rel = path.relative_to(PACKAGE)
        figure_tags.append(f'<div class="card"><h3>{html.escape(path.stem)}</h3><img src="{rel.as_posix()}"></div>')
    video_tags = []
    for path in sorted(VIDEOS.glob("*.gif")):
        rel = path.relative_to(PACKAGE)
        video_tags.append(f'<div class="card"><h3>{html.escape(path.stem)}</h3><img src="{rel.as_posix()}"></div>')
    html_text = f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>Paper Reproduction: UAV Landing on Moving Platform</title>
<style>
body {{ margin: 0; font-family: Arial, sans-serif; color: #202124; background: #f5f6f8; }}
header {{ padding: 28px 36px; background: white; border-bottom: 1px solid #ddd; }}
main {{ max-width: 1180px; margin: 0 auto; padding: 26px; }}
h1 {{ margin: 0 0 8px; font-size: 28px; }}
h2 {{ margin-top: 32px; }}
.note {{ color: #4b5563; line-height: 1.6; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 18px; }}
.card {{ background: white; border: 1px solid #ddd; border-radius: 8px; padding: 16px; margin-bottom: 18px; }}
img {{ width: 100%; height: auto; }}
table {{ border-collapse: collapse; width: 100%; background: white; font-size: 13px; }}
th, td {{ border: 1px solid #ddd; padding: 7px 8px; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
code {{ background: #eef1f4; padding: 2px 5px; border-radius: 4px; }}
</style>
</head>
<body>
<header>
<h1>논문 재현 중심 강화학습 기반 UAV 이동 플랫폼 착륙 결과</h1>
<p class="note">원논문의 Group 1 / Group 2 구조, paper action, paper observation, reward 식, Table I 파라미터를 최대한 반영한 MuJoCo 기반 재현 패키지다.</p>
</header>
<main>
<section class="card">
<h2>핵심 실험 구조</h2>
<p class="note">Group 1은 논문처럼 4개 training trajectory와 동일한 4개 evaluation trajectory를 사용한다. Group 2는 Group 1의 4개에 4개 trajectory를 추가한 총 8개 training trajectory로 학습하고, 서로 다른 4개 unseen test trajectory에서 평가한다.</p>
<p class="note">논문식 주요 지표는 <b>training return</b>, <b>evaluation return</b>, <b>success rate in evaluation</b>이다. 여기서 success rate는 논문 본문 설명에 맞춰 horizontal distance threshold 기반 지표를 주 지표로 두고, strict x/y/z threshold 성공률은 보조 지표로 함께 기록한다.</p>
</section>
<section class="card">
<h2>논문 수식 및 파라미터 반영</h2>
<p class="note">Quadrotor dynamics는 <code>p_dot=v</code>, <code>m v_dot=f R e3 - m g e3</code>, <code>R_dot=R Omega_hat</code>, <code>J Omega_dot + Omega x J Omega = tau</code> 구조를 참고하여 pitch/roll/yaw-rate/thrust action으로 적분한다. Platform은 비홀로노믹 이동체로 보고, task별 deterministic trajectory 함수 <code>p_p(t)</code>와 finite-difference velocity를 사용한다.</p>
<p class="note">Reward는 논문의 piecewise 구조를 따른다. threshold 안에서는 <code>c1 - c2*d - |vz| - |dv_t-dv_t-1|</code>, 그 밖에서는 <code>-c3*d - |dv_t-dv_t-1|</code>를 사용한다.</p>
<pre>{html.escape(json.dumps(params, indent=2, ensure_ascii=False))}</pre>
</section>
<section>
<h2>최종 요약</h2>
{summary_html}
</section>
<section>
<h2>학습 곡선과 최종 비교</h2>
<div class="grid">{''.join(figure_tags)}</div>
</section>
<section>
<h2>성공 영상</h2>
<div class="grid">{''.join(video_tags) or '<p class="note">아직 기록된 GIF가 없습니다.</p>'}</div>
</section>
<section>
<h2>Task별 결과</h2>
{by_task_html}
</section>
<section>
<h2>Trajectory 구성</h2>
{task_html}
</section>
</main>
</body>
</html>
"""
    (PACKAGE / "index.html").write_text(html_text, encoding="utf-8")

    report = f"""# 논문 재현 중심 최종 결과

## 실험 설계

- Group 1: `train_line_slow`, `train_line_fast`, `train_sine_low`, `train_sine_high` 4개로 학습 및 동일 경로 평가
- Group 2: Group 1 4개 + `train_arc_left`, `train_arc_right`, `train_zigzag_small`, `train_zigzag_large` 총 8개로 학습, `test_line_mid`, `test_arc_wide`, `test_sine_shifted`, `test_zigzag_unseen` 4개 unseen 평가
- 비교 알고리즘: PPO, DDPG, TD3, SAC, Pro(Adapter-Meta-SAC)
- 주요 지표: training return, evaluation return, paper-style horizontal success rate
- 보조 지표: strict success rate, mean distance, horizontal/vertical distance, mean steps

## 논문 반영 사항

- Observation: `O = {{p, v, p_p}}`
- Action: `A = {{theta_d, phi_d, psi_d, f_d}}`
- Reward: 논문 식 (5)-(8)의 distance / z velocity / horizontal relative speed-delta 구조
- System parameters: Table I의 mass, gravity, inertia, action limit, thrust limit, threshold, c1/c2/c3, discount, latent dimension
- Task split: Group 1은 4개 trajectory, Group 2는 8개 training trajectory + 4개 unseen test trajectory

## 결과 파일

- HTML: `index.html`
- 최종 요약 CSV: `summary.csv`
- Task별 결과 CSV: `by_task.csv`
- 학습 곡선 CSV: `learning_curves.csv`
- Episode training log CSV: `training_log.csv`
- Excel: `paper_reproduction_results.xlsx`
"""
    (PACKAGE / "PAPER_REPRODUCTION_FINAL_REPORT_KO.md").write_text(report, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    tasks = write_task_definition()
    learning = load_learning()
    training = load_training()
    evaluations = load_evaluations()
    summary, by_task = summarize_evaluations(evaluations)

    if not learning.empty:
        learning.to_csv(PACKAGE / "learning_curves.csv", index=False)
        for group in ["Group 1", "Group 2"]:
            plot_learning_curve(
                learning,
                group,
                "paper_horizontal_success_rate",
                "paper-style success rate",
                f"{group} Success Rate in Evaluation",
                FIGURES / f"{group.lower().replace(' ', '_')}_success_rate.png",
            )
            plot_learning_curve(
                learning,
                group,
                "mean_return",
                "evaluation return",
                f"{group} Evaluation Return",
                FIGURES / f"{group.lower().replace(' ', '_')}_evaluation_return.png",
            )
            plot_learning_curve(
                learning,
                group,
                "mean_distance",
                "mean final distance [m]",
                f"{group} Mean Final Distance",
                FIGURES / f"{group.lower().replace(' ', '_')}_mean_distance.png",
            )
    if not training.empty:
        training.to_csv(PACKAGE / "training_log.csv", index=False)
        for group in ["Group 1", "Group 2"]:
            plot_training_return(training, group, FIGURES / f"{group.lower().replace(' ', '_')}_training_return.png")
    if not evaluations.empty:
        evaluations.to_csv(PACKAGE / "raw_evaluation.csv", index=False)
    if not summary.empty:
        summary.to_csv(PACKAGE / "summary.csv", index=False)
        for group in ["Group 1", "Group 2"]:
            plot_final_bars(summary, group, FIGURES / f"{group.lower().replace(' ', '_')}_final_comparison.png")
    if not by_task.empty:
        by_task.to_csv(PACKAGE / "by_task.csv", index=False)

    copy_media()
    trajectory_figures = []
    for path in sorted(TRAJECTORIES.glob("*.csv")):
        trajectory_figures.append(plot_trajectory_from_csv(path, path.stem))

    try:
        with pd.ExcelWriter(PACKAGE / "paper_reproduction_results.xlsx") as writer:
            if not summary.empty:
                summary.to_excel(writer, sheet_name="summary", index=False)
            if not by_task.empty:
                by_task.to_excel(writer, sheet_name="by_task", index=False)
            if not learning.empty:
                learning.to_excel(writer, sheet_name="learning", index=False)
            tasks.to_excel(writer, sheet_name="task_definition", index=False)
    except Exception:
        pass

    write_report(learning, training, summary, by_task, tasks, trajectory_figures)
    print(f"package={PACKAGE}")


if __name__ == "__main__":
    main()
