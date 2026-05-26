from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "artifacts" / "capstone_tracking" / "package"
FIGURES = PACKAGE / "figures"
TRAJECTORIES = PACKAGE / "trajectories"
LOG_ROOT = ROOT / "artifacts" / "capstone_tracking"

ALGORITHMS = ["PPO", "DDPG", "TD3", "SAC"]
GROUPS = ["g1", "g2"]
CONDITIONS = ["nominal", "jitter"]
COLORS = {
    "PPO": "#4C78A8",
    "DDPG": "#F58518",
    "TD3": "#54A24B",
    "SAC": "#B279A2",
}

PAD_HALF_X = 0.45
PAD_HALF_Y = 0.30
VERTICAL_THRESHOLD = 0.12


def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(PACKAGE / name, encoding="utf-8-sig")


def pct(value: float) -> str:
    return f"{100.0 * float(value):.1f}%"


def meters(value: float) -> str:
    return f"{float(value):.3f} m"


def fmt_float(value: float, digits: int = 1) -> str:
    return f"{float(value):.{digits}f}"


def ordered(frame: pd.DataFrame, column: str = "algorithm") -> pd.DataFrame:
    order = {name: idx for idx, name in enumerate(ALGORITHMS)}
    return frame.assign(_order=frame[column].map(order).fillna(999)).sort_values("_order").drop(columns="_order")


def ema(values: pd.Series, span: int = 2) -> pd.Series:
    return values.ewm(span=span, adjust=False).mean()


def prepare_learning() -> pd.DataFrame:
    data = read_csv("tracking_learning_curve.csv")
    for col in [
        "step",
        "success_rate",
        "mean_distance",
        "mean_horizontal_distance",
        "mean_vertical_distance",
        "mean_steps",
        "score",
    ]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data["group"] = data["group"].str.lower()
    data["algorithm"] = data["algorithm"].str.upper()
    # G1 is logged as split=train and G2 is logged as split=test because G2
    # evaluates held-out trajectories. Keep both so the dashboard can compare
    # seen-task learning and unseen-task generalization curves.
    return data.copy()


def prepare_train_return() -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for group in GROUPS:
        log_dir = LOG_ROOT / ("group1" if group == "g1" else "group2") / "logs"
        for algo in ALGORITHMS:
            path = log_dir / f"{algo.lower()}_train.csv"
            if not path.exists():
                continue
            frame = pd.read_csv(path)
            if "episode_return" not in frame:
                continue
            frame["algorithm"] = algo
            frame["group"] = group
            frame["step"] = pd.to_numeric(frame["step"], errors="coerce")
            frame["episode_return"] = pd.to_numeric(frame["episode_return"], errors="coerce")
            rows.append(frame[["group", "algorithm", "step", "episode_return"]].dropna())
    if not rows:
        return pd.DataFrame(columns=["group", "algorithm", "step", "episode_return"])
    return pd.concat(rows, ignore_index=True)


def plot_success_curve(learning: pd.DataFrame, group: str) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True, sharey=True)
    fig.suptitle(f"{group.upper()} validation success rate", fontsize=16, fontweight="bold")
    for ax, algo in zip(axes.flat, ALGORITHMS):
        frame = learning[(learning["group"].eq(group)) & (learning["algorithm"].eq(algo))].sort_values("step")
        if frame.empty:
            ax.set_visible(False)
            continue
        color = COLORS[algo]
        ax.scatter(frame["step"], frame["success_rate"], color=color, s=42, label="raw validation success", zorder=3)
        ax.plot(frame["step"], ema(frame["success_rate"]), color=color, linewidth=2.4, label="EMA smoothing")
        ax.plot(
            frame["step"],
            frame["success_rate"].cummax(),
            color=color,
            linewidth=2.0,
            linestyle="--",
            label="best-so-far",
        )
        ax.set_title(algo)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.set_ylabel("success rate")
        ax.set_xlabel("training steps")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=3, frameon=True)
    fig.text(
        0.5,
        0.01,
        "Validation is performed every 10k steps, so raw curves can appear discrete/noisy.",
        ha="center",
        fontsize=10,
        color="#555",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.86))
    out = FIGURES / f"learning_{group}_success_paperstyle.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_distance_curve(learning: pd.DataFrame, group: str) -> Path:
    fig, ax = plt.subplots(figsize=(11, 6))
    for algo in ALGORITHMS:
        frame = learning[(learning["group"].eq(group)) & (learning["algorithm"].eq(algo))].sort_values("step")
        if frame.empty:
            continue
        color = COLORS[algo]
        ax.scatter(frame["step"], frame["mean_distance"], color=color, alpha=0.45, s=35)
        ax.plot(frame["step"], ema(frame["mean_distance"]), color=color, linewidth=2.4, label=f"{algo} EMA")
    ax.set_title(f"{group.upper()} validation mean final distance")
    ax.set_xlabel("training steps")
    ax.set_ylabel("mean final distance [m]")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2)
    ax.text(
        0.5,
        -0.16,
        "Raw points are 10k-step validation results; solid lines show EMA smoothing.",
        transform=ax.transAxes,
        ha="center",
        color="#555",
    )
    fig.tight_layout()
    out = FIGURES / f"learning_{group}_distance_paperstyle.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_eval_score_curve(learning: pd.DataFrame, group: str) -> Path:
    fig, ax = plt.subplots(figsize=(11, 6))
    for algo in ALGORITHMS:
        frame = learning[(learning["group"].eq(group)) & (learning["algorithm"].eq(algo))].sort_values("step")
        if frame.empty:
            continue
        color = COLORS[algo]
        ax.scatter(frame["step"], frame["score"], color=color, alpha=0.45, s=35)
        ax.plot(frame["step"], ema(frame["score"]), color=color, linewidth=2.4, label=f"{algo} EMA")
    ax.axhline(0, color="#777", linewidth=1.0, linestyle=":")
    ax.set_title(f"{group.upper()} validation evaluation score")
    ax.set_xlabel("training steps")
    ax.set_ylabel("score = success_rate x 100 - mean_distance")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2)
    ax.text(
        0.5,
        -0.16,
        "Checkpoint validation logs store score, success, and distance; episodic return is summarized separately from train/final-eval logs.",
        transform=ax.transAxes,
        ha="center",
        color="#555",
    )
    fig.tight_layout()
    out = FIGURES / f"learning_{group}_eval_score_paperstyle.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_train_return_curve(returns: pd.DataFrame, group: str) -> Path:
    fig, ax = plt.subplots(figsize=(11, 6))
    for algo in ALGORITHMS:
        frame = returns[(returns["group"].eq(group)) & (returns["algorithm"].eq(algo))].sort_values("step")
        if frame.empty:
            continue
        color = COLORS[algo]
        ax.scatter(frame["step"], frame["episode_return"], color=color, alpha=0.12, s=12)
        smooth = frame["episode_return"].rolling(12, min_periods=1).mean()
        ax.plot(frame["step"], smooth, color=color, linewidth=2.1, label=f"{algo} rolling mean")
    ax.set_title(f"{group.upper()} episode return during training")
    ax.set_xlabel("training steps")
    ax.set_ylabel("episode return")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2)
    ax.text(
        0.5,
        -0.16,
        "Return curve uses stored training monitor logs; checkpoint validation CSV stores success/distance/score only.",
        transform=ax.transAxes,
        ha="center",
        color="#555",
    )
    fig.tight_layout()
    out = FIGURES / f"learning_{group}_return_trainlog.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_final_metrics(summary: pd.DataFrame, condition: str) -> Path:
    metrics = [
        ("landing_success_rate", "success rate", "%", 100.0),
        ("mean_distance", "final distance", "m", 1.0),
        ("mean_horizontal_distance", "horizontal distance", "m", 1.0),
        ("mean_vertical_distance", "vertical distance", "m", 1.0),
        ("mean_steps", "episode steps", "steps", 1.0),
    ]
    frame = ordered(summary[summary["condition"].eq(condition)].copy())
    fig, axes = plt.subplots(1, len(metrics), figsize=(18, 4.8))
    x = np.arange(len(ALGORITHMS))
    width = 0.36
    offsets = {"g1": -width / 2, "g2": width / 2}
    for ax, (col, title, unit, scale) in zip(axes, metrics):
        for group in GROUPS:
            values = []
            subset = frame[frame["group"].eq(group)].set_index("algorithm")
            for algo in ALGORITHMS:
                values.append(float(subset.loc[algo, col]) * scale if algo in subset.index else np.nan)
            ax.bar(x + offsets[group], values, width=width, label=group.upper())
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(ALGORITHMS, rotation=25)
        ax.set_ylabel(unit)
        ax.grid(True, axis="y", alpha=0.25)
        if col == "landing_success_rate":
            ax.set_ylim(0, 105)
    axes[0].legend()
    fig.suptitle(f"Final {condition} comparison", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = FIGURES / f"final_{condition}_metrics_paperstyle.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def trajectory_set(csv_name: str, title: str) -> Path:
    tr = pd.read_csv(TRAJECTORIES / csv_name)
    for col in tr.columns:
        if col not in {"success", "collision"}:
            tr[col] = pd.to_numeric(tr[col], errors="coerce")
    dx = tr["drone_x"] - tr["platform_x"]
    dy = tr["drone_y"] - tr["platform_y"]
    dz = tr["drone_z"] - tr["platform_z"]
    final = tr.iloc[-1]
    success_mask = tr["success"].astype(str).str.lower().isin(["true", "1"])
    event_idx = int(success_mask.idxmax()) if success_mask.any() else len(tr) - 1
    event_label = "touchdown/success" if success_mask.any() else "final state"

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4))
    fig.suptitle(title, fontsize=16, fontweight="bold")

    axes[0].plot(tr["platform_x"], tr["platform_y"], color="#4C78A8", linewidth=2.4, label="platform")
    axes[0].plot(tr["drone_x"], tr["drone_y"], color="#E45756", linewidth=2.4, label="UAV")
    axes[0].scatter(tr["platform_x"].iloc[0], tr["platform_y"].iloc[0], color="#4C78A8", s=35, label="platform start")
    axes[0].scatter(tr["drone_x"].iloc[0], tr["drone_y"].iloc[0], color="#E45756", s=35, label="UAV start")
    axes[0].scatter(tr["drone_x"].iloc[event_idx], tr["drone_y"].iloc[event_idx], marker="*", color="#1B9E77", s=150, label=event_label)
    axes[0].set_title("World-frame top-down XY")
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].axis("equal")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].add_patch(
        Rectangle(
            (-PAD_HALF_X, -PAD_HALF_Y),
            2 * PAD_HALF_X,
            2 * PAD_HALF_Y,
            fill=False,
            color="black",
            linewidth=2,
            label="pad footprint",
        )
    )
    axes[1].axhline(0, color="#888", linewidth=0.8)
    axes[1].axvline(0, color="#888", linewidth=0.8)
    axes[1].plot(dx, dy, color="#E45756", linewidth=2.4, label="UAV relative path")
    axes[1].scatter(dx.iloc[0], dy.iloc[0], color="#E45756", s=35, label="start")
    axes[1].scatter(dx.iloc[event_idx], dy.iloc[event_idx], marker="*", color="#1B9E77", s=150, label=event_label)
    axes[1].set_title("Platform-relative XY + pad")
    axes[1].set_xlabel("dx [m]")
    axes[1].set_ylabel("dy [m]")
    axes[1].axis("equal")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    axes[2].plot(tr["time"], tr["horizontal_distance"], color="#54A24B", linewidth=2.4, label="horizontal distance")
    axes[2].plot(tr["time"], tr["vertical_distance"], color="#F58518", linewidth=2.4, label="vertical distance")
    axes[2].axhline(PAD_HALF_X, color="#54A24B", linestyle="--", label="horizontal threshold 0.45m")
    axes[2].axhline(VERTICAL_THRESHOLD, color="#F58518", linestyle="--", label="vertical threshold 0.12m")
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
        f"final h={final['horizontal_distance']:.2f}m, z={final['vertical_distance']:.2f}m",
        transform=axes[2].transAxes,
        bbox={"facecolor": "white", "edgecolor": "#ccc", "alpha": 0.85},
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = FIGURES / f"rep_{csv_name.replace('.csv', '')}_paperstyle_set.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def summary_matrix(summary: pd.DataFrame) -> str:
    table = summary.pivot_table(
        index=["group", "condition"],
        columns="algorithm",
        values=["landing_success_rate", "mean_distance"],
        aggfunc="first",
    )
    rows = []
    for group in GROUPS:
        for condition in CONDITIONS:
            cells = []
            for algo in ALGORITHMS:
                try:
                    success = table.loc[(group, condition), ("landing_success_rate", algo)]
                    dist = table.loc[(group, condition), ("mean_distance", algo)]
                    cells.append(f"{pct(success)} / {float(dist):.2f}m")
                except KeyError:
                    cells.append("-")
            rows.append([group.upper(), condition, *cells])
    out = pd.DataFrame(rows, columns=["Group", "Condition", *ALGORITHMS])
    return out.to_html(index=False, classes="results-table", border=0)


def final_table(summary: pd.DataFrame, condition: str) -> str:
    frame = ordered(summary[summary["condition"].eq(condition)].copy())
    frame["Group"] = frame["group"].str.upper()
    frame["Algorithm"] = frame["algorithm"]
    frame["Success"] = frame["landing_success_rate"].map(pct)
    frame["Mean final distance"] = frame["mean_distance"].map(meters)
    frame["Mean horizontal"] = frame["mean_horizontal_distance"].map(meters)
    frame["Mean vertical"] = frame["mean_vertical_distance"].map(meters)
    frame["Mean steps"] = frame["mean_steps"].map(lambda x: fmt_float(x, 1))
    frame["Mean return"] = frame["mean_return"].map(lambda x: fmt_float(x, 1))
    return frame[
        [
            "Group",
            "Algorithm",
            "Success",
            "Mean final distance",
            "Mean horizontal",
            "Mean vertical",
            "Mean steps",
            "Mean return",
        ]
    ].to_html(index=False, classes="results-table", border=0)


def write_html(summary: pd.DataFrame) -> None:
    nominal_table = final_table(summary, "nominal")
    jitter_table = final_table(summary, "jitter")
    html = f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Capstone Tracking Benchmark Dashboard</title>
<style>
body{{font-family:Arial,sans-serif;margin:0;background:#f5f7fa;color:#1f2933;line-height:1.45}}
main{{max-width:1280px;margin:0 auto;padding:28px 20px 48px}}
section{{background:white;border:1px solid #d8dee6;border-radius:8px;padding:18px;margin-top:18px}}
h1{{margin:0 0 8px}} h2{{margin:0 0 12px;font-size:21px}} h3{{margin:14px 0 8px;font-size:16px}}
img{{max-width:100%;border:1px solid #d8dee6;border-radius:6px;background:white}}
a{{color:#1f66d1}} .links a{{margin-right:14px}}
.results-table{{width:100%;border-collapse:collapse;font-size:13px;margin-top:8px}}
.results-table th,.results-table td{{border-bottom:1px solid #e5eaf0;padding:8px;text-align:right;vertical-align:middle}}
.results-table th:first-child,.results-table td:first-child{{text-align:left}}
.note{{background:#eef6ff;border-left:4px solid #1f66d1;padding:12px 14px;border-radius:6px}}
.warn{{background:#fff7e8;border-left:4px solid #f58518;padding:12px 14px;border-radius:6px}}
.grid2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:14px}}
.grid3{{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px}}
.card{{border:1px solid #e5eaf0;border-radius:8px;padding:12px;background:#fbfcfe}}
.metric{{font-size:18px;font-weight:bold}}
ul{{margin-top:6px}}
</style>
</head>
<body><main>
<h1>Capstone Tracking Benchmark Dashboard</h1>
<p class="links"><a href="MEETING_BRIEF_KO.md">Meeting Brief</a><a href="CAPSTONE_TRACKING_REPORT_KO.md">Korean Report</a><a href="CAPSTONE_TRACKING_RESULTS.xlsx">Excel</a><a href="tracking_summary.csv">Summary CSV</a><a href="tracking_by_task.csv">Task CSV</a><a href="tracking_learning_curve.csv">Learning CSV</a></p>

<section>
<h2>0. 원논문 비교 방식 참고</h2>
<p class="note">이 benchmark도 원논문식 비교 흐름을 참고해서 <b>success rate</b>, <b>return/score learning curve</b>, <b>trajectory visualization</b>을 주요 평가 항목으로 사용한다. 목표는 “최종적으로 누가 잘했는가”뿐 아니라 “누가 더 빨리 배우고, 누가 더 안정적으로 수렴하는가”를 함께 보는 것이다.</p>
<p class="warn">Checkpoint validation은 10k step마다 수행되어 raw success curve가 계단형/이산적이며 noisy하게 보일 수 있다. 그래서 success figure에는 raw point, EMA smoothing, best-so-far curve를 같이 표시했다. 현재 checkpoint evaluation CSV에는 episodic return이 저장되어 있지 않아, 학습 중 return figure는 training monitor의 episode_return을 사용하고 checkpoint 지표는 validation score = success_rate x 100 - mean_distance로 별도 표시했다.</p>
</section>

<section>
<h2>1. 최종 요약</h2>
<p class="note">표 안 값은 <b>success rate / mean final distance</b>이다. 최종 평가는 각 algorithm/group/condition마다 4 tasks x 20 episodes = 80 episodes로 수행했다.</p>
{summary_matrix(summary)}
<h3>핵심 해석</h3>
<ul>
<li><b>PPO</b>: seen-task인 G1에서 가장 안정적인 baseline이며, nominal 100%, jitter 88.8%로 가장 균형적이다.</li>
<li><b>SAC</b>: unseen-task인 G2 일반화가 가장 좋다. G2 nominal/jitter 모두 100%이고 평균 최종 거리도 가장 작다.</li>
<li><b>DDPG/TD3</b>: DDPG는 일부 task에서 성공하지만 안정성이 낮고, TD3는 이 설정에서 수렴 실패/부분 성공 경향이 뚜렷하다.</li>
</ul>
</section>

<section>
<h2>2. Learning Curves</h2>
<p class="note">각 Group마다 success, return, mean final distance를 분리했다. success는 raw validation point, EMA smoothing, best-so-far를 함께 보여준다.</p>
<div class="grid2">
<div class="card"><h3>Group1 validation success rate</h3><img src="figures/learning_g1_success_paperstyle.png"></div>
<div class="card"><h3>Group2 validation success rate</h3><img src="figures/learning_g2_success_paperstyle.png"></div>
<div class="card"><h3>Group1 episode return during training</h3><img src="figures/learning_g1_return_trainlog.png"></div>
<div class="card"><h3>Group2 episode return during training</h3><img src="figures/learning_g2_return_trainlog.png"></div>
<div class="card"><h3>Group1 validation evaluation score</h3><img src="figures/learning_g1_eval_score_paperstyle.png"></div>
<div class="card"><h3>Group2 validation evaluation score</h3><img src="figures/learning_g2_eval_score_paperstyle.png"></div>
<div class="card"><h3>Group1 mean final distance</h3><img src="figures/learning_g1_distance_paperstyle.png"></div>
<div class="card"><h3>Group2 mean final distance</h3><img src="figures/learning_g2_distance_paperstyle.png"></div>
</div>
</section>

<section>
<h2>3. Final Comparison</h2>
<p class="note">Final comparison은 nominal과 jitter를 분리했다. 표는 success rate, mean final distance, mean horizontal distance, mean vertical distance, mean steps, mean return을 함께 보여준다.</p>
<div class="grid2">
<div class="card"><h3>Nominal metrics</h3><img src="figures/final_nominal_metrics_paperstyle.png"></div>
<div class="card"><h3>Jitter metrics</h3><img src="figures/final_jitter_metrics_paperstyle.png"></div>
</div>
<h3>Nominal result table</h3>
{nominal_table}
<h3>Jitter result table</h3>
{jitter_table}
</section>

<section>
<h2>4. Task-wise Results</h2>
<div class="grid2">
<div class="card"><h3>G1 Nominal</h3><img src="figures/g1_nominal_heatmap.png"></div>
<div class="card"><h3>G1 Jitter</h3><img src="figures/g1_jitter_heatmap.png"></div>
<div class="card"><h3>G2 Nominal</h3><img src="figures/g2_nominal_heatmap.png"></div>
<div class="card"><h3>G2 Jitter</h3><img src="figures/g2_jitter_heatmap.png"></div>
</div>
</section>

<section>
<h2>5. Representative Trajectory Evidence</h2>
<p class="note">3D plot은 보조 시각화다. 실제 착륙 근거는 world-frame top-down XY, platform-relative XY + pad footprint, distance-over-time threshold 세트로 판단한다. relative XY에서 검은 사각형은 패드 범위 [-0.45,0.45] x [-0.30,0.30]이다.</p>
<div class="card"><h3>SAC | G2 | nominal | test_zigzag_unseen | SUCCESS</h3><img src="figures/rep_sac_g2_tracking_landing_paperstyle_set.png"><h3>3D auxiliary view</h3><img src="figures/sac_g2_tracking_landing_3d.png"><h3>GIF</h3><img src="videos/sac_g2_tracking_landing.gif"></div>
<div class="card"><h3>PPO | G1 | nominal | train_line_fast | SUCCESS</h3><img src="figures/rep_ppo_g1_tracking_landing_paperstyle_set.png"><h3>3D auxiliary view</h3><img src="figures/ppo_g1_tracking_landing_3d.png"><h3>GIF</h3><img src="videos/ppo_g1_tracking_landing.gif"></div>
<div class="card"><h3>DDPG | G2 | nominal | test_line_mid | SUCCESS representative, partial algorithm</h3><img src="figures/rep_ddpg_g2_tracking_partial_paperstyle_set.png"><h3>3D auxiliary view</h3><img src="figures/ddpg_g2_tracking_partial_3d.png"><h3>GIF</h3><img src="videos/ddpg_g2_tracking_partial.gif"></div>
</section>

<section>
<h2>6. Partial / Failure Gallery</h2>
<p class="note">실패/부분 성공은 성공 trajectory와 분리해서 보여준다. 여기서는 relative XY가 패드 바깥으로 벗어나는지와 distance threshold를 만족하지 못하는지를 확인한다.</p>
<div class="card"><h3>TD3 | G1 | nominal | train_line_fast | FAILURE</h3><img src="figures/rep_td3_g1_tracking_failure_paperstyle_set.png"><h3>GIF</h3><img src="videos/td3_g1_tracking_failure.gif"></div>
</section>
</main></body></html>
"""
    (PACKAGE / "index.html").write_text(html, encoding="utf-8")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary = read_csv("tracking_summary.csv")
    summary["group"] = summary["group"].str.lower()
    summary["algorithm"] = summary["algorithm"].str.upper()
    for col in [
        "landing_success_rate",
        "mean_distance",
        "mean_horizontal_distance",
        "mean_vertical_distance",
        "mean_steps",
        "mean_return",
    ]:
        summary[col] = pd.to_numeric(summary[col], errors="coerce")

    learning = prepare_learning()
    returns = prepare_train_return()

    for group in GROUPS:
        plot_success_curve(learning, group)
        plot_eval_score_curve(learning, group)
        plot_distance_curve(learning, group)
        plot_train_return_curve(returns, group)

    for condition in CONDITIONS:
        plot_final_metrics(summary, condition)

    trajectory_set("sac_g2_tracking_landing.csv", "SAC | G2 | nominal | test_zigzag_unseen | SUCCESS")
    trajectory_set("ppo_g1_tracking_landing.csv", "PPO | G1 | nominal | train_line_fast | SUCCESS")
    trajectory_set("ddpg_g2_tracking_partial.csv", "DDPG | G2 | nominal | test_line_mid | SUCCESS representative, partial algorithm")
    trajectory_set("td3_g1_tracking_failure.csv", "TD3 | G1 | nominal | train_line_fast | FAILURE")

    write_html(summary)
    print(f"updated {PACKAGE / 'index.html'}")


if __name__ == "__main__":
    main()
