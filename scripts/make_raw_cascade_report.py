#!/usr/bin/env python3
"""Build a report for the raw-action cascaded-controller reproduction attempt."""

from __future__ import annotations

import html
import shutil
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "artifacts" / "raw_cascade_reproduction"
PACKAGE = SRC / "package"
FIGURES = PACKAGE / "figures"
VIDEOS = PACKAGE / "videos"
DATA = PACKAGE / "data"

PAD_X = 0.45
PAD_Y = 0.30
Z_TH = 0.12


def ensure_dirs() -> None:
    if PACKAGE.exists():
        shutil.rmtree(PACKAGE)
    for path in [PACKAGE, FIGURES, VIDEOS, DATA]:
        path.mkdir(parents=True, exist_ok=True)


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def summarize_eval(path: Path, label: str, setting: str) -> dict[str, object]:
    frame = read(path)
    for col in ["success", "paper_horizontal_success", "distance", "horizontal_distance", "vertical_distance", "return", "steps"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return {
        "setting": setting,
        "model": label,
        "episodes": len(frame),
        "success_rate": float(frame["success"].mean()),
        "paper_horizontal_success_rate": float(frame["paper_horizontal_success"].mean()),
        "mean_return": float(frame["return"].mean()),
        "mean_distance": float(frame["distance"].mean()),
        "mean_horizontal_distance": float(frame["horizontal_distance"].mean()),
        "mean_vertical_distance": float(frame["vertical_distance"].mean()),
        "mean_steps": float(frame["steps"].mean()),
    }


def pct(value: float) -> str:
    return f"{100.0 * float(value):.1f}%"


def table_html(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    out = ["<table><thead><tr>"]
    for col in cols:
        out.append(f"<th>{html.escape(col)}</th>")
    out.append("</tr></thead><tbody>")
    for _, row in frame.iterrows():
        out.append("<tr>")
        for col in cols:
            value = row[col]
            if col.endswith("rate"):
                text = pct(value)
            elif isinstance(value, float):
                text = f"{value:.3f}"
            else:
                text = str(value)
            out.append(f"<td>{html.escape(text)}</td>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def table_md(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in frame.iterrows():
        values = []
        for col in cols:
            value = row[col]
            if col.endswith("rate"):
                values.append(pct(value))
            elif isinstance(value, float):
                values.append(f"{value:.3f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def build_summary() -> tuple[pd.DataFrame, pd.DataFrame]:
    items = [
        (SRC / "easy_line" / "evaluations" / "sac_best_landing.csv", "Pure SAC", "single line, easy curriculum"),
        (SRC / "bc_line_v2" / "evaluations" / "sac_best_landing.csv", "BC + SAC", "single line, easy curriculum"),
        (SRC / "bc_line_v2" / "evaluations" / "sac_best_g1_landing.csv", "BC + SAC line-trained", "Group1 four-task evaluation"),
        (SRC / "bc_group1" / "evaluations" / "sac_best_g1_landing.csv", "BC + SAC Group1-trained", "Group1 four-task evaluation"),
        (SRC / "bc_group1" / "evaluations" / "sac_best_g2test_landing.csv", "BC + SAC Group1-trained", "unseen test evaluation"),
    ]
    rows = [summarize_eval(path, label, setting) for path, label, setting in items if path.exists()]
    summary = pd.DataFrame(rows)
    by_task_rows = []
    for path, label, setting in items:
        if not path.exists():
            continue
        frame = read(path)
        for col in ["success", "paper_horizontal_success", "distance", "horizontal_distance", "vertical_distance", "return", "steps"]:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        task = (
            frame.groupby("task", as_index=False)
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
        task.insert(0, "model", label)
        task.insert(0, "setting", setting)
        by_task_rows.append(task)
    by_task = pd.concat(by_task_rows, ignore_index=True) if by_task_rows else pd.DataFrame()
    return summary, by_task


def plot_learning() -> None:
    sources = [
        (SRC / "easy_line" / "logs" / "sac_eval.csv", "Pure SAC single-line"),
        (SRC / "bc_line_v2" / "logs" / "sac_eval.csv", "BC+SAC single-line"),
        (SRC / "bc_group1" / "logs" / "sac_eval.csv", "BC+SAC Group1"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for path, label in sources:
        if not path.exists():
            continue
        frame = read(path).sort_values("step")
        axes[0].plot(frame["step"], frame["success_rate"], marker="o", label=label)
        axes[1].plot(frame["step"], frame["mean_distance"], marker="o", label=label)
    axes[0].set_title("Validation landing success")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].set_ylabel("success rate")
    axes[1].set_title("Validation mean final distance")
    axes[1].set_ylabel("distance [m]")
    for ax in axes:
        ax.set_xlabel("training steps")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "raw_cascade_learning.png", dpi=180)
    plt.close(fig)


def plot_summary(summary: pd.DataFrame) -> None:
    if summary.empty:
        return
    labels = [f"{row.model}\n{row.setting}" for row in summary.itertuples()]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    axes[0].bar(labels, summary["success_rate"])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Landing success")
    axes[1].bar(labels, summary["paper_horizontal_success_rate"], color="#4C78A8")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Paper horizontal success")
    axes[2].bar(labels, summary["mean_distance"], color="#F58518")
    axes[2].set_title("Mean distance [m]")
    for ax in axes:
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "raw_cascade_summary.png", dpi=180)
    plt.close(fig)


def plot_trajectory(path: Path, name: str) -> None:
    if not path.exists():
        return
    rows = read(path)
    dx = rows["drone_x"] - rows["platform_x"]
    dy = rows["drone_y"] - rows["platform_y"]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    axes[0].plot(rows["platform_x"], rows["platform_y"], label="platform", color="#4C78A8")
    axes[0].plot(rows["drone_x"], rows["drone_y"], label="UAV", color="#E45756")
    axes[0].set_title("World XY")
    axes[0].axis("equal")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].add_patch(Rectangle((-PAD_X, -PAD_Y), PAD_X * 2, PAD_Y * 2, fill=False, linewidth=2))
    axes[1].plot(dx, dy, color="#E45756")
    axes[1].scatter(dx.iloc[-1], dy.iloc[-1], color="#E45756")
    axes[1].set_title("Platform-relative XY + pad")
    axes[1].axis("equal")
    axes[1].grid(alpha=0.25)
    axes[2].plot(rows["time"], rows["horizontal_distance"], label="horizontal")
    axes[2].plot(rows["time"], rows["vertical_distance"], label="vertical")
    axes[2].axhline(PAD_X, linestyle="--", color="#4C78A8", label="x pad half-width")
    axes[2].axhline(Z_TH, linestyle="--", color="#F58518", label="z threshold")
    axes[2].set_title("Distance over time")
    axes[2].set_xlabel("time [s]")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=8)
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", dpi=180)
    plt.close(fig)


def copy_assets() -> None:
    for source in [
        SRC / "bc_line_v2" / "videos" / "sac_raw_cascade_success.gif",
        SRC / "bc_group1" / "videos" / "sac_raw_cascade_g1_success.gif",
    ]:
        if source.exists():
            shutil.copy2(source, VIDEOS / source.name)
    for source in SRC.glob("**/*.csv"):
        if "package" not in source.parts:
            target = DATA / "_".join(source.relative_to(SRC).parts)
            shutil.copy2(source, target)


def write_report(summary: pd.DataFrame, by_task: pd.DataFrame) -> None:
    report = f"""# Raw Action Cascaded Controller 재현 추가 실험

## 목적

이 실험은 velocity command로 바꾸지 않고, 논문식 action인 `pitch / roll / yaw-rate / thrust`를 유지한 상태에서 원논문과 더 비슷한 성공 결과가 나오는지 확인하기 위한 추가 재현 실험이다.

## 바꾼 점

- `control_mode=cascade`: RL action은 그대로 두고 내부에서 attitude/thrust low-level response를 추가했다.
- `reward_mode=paper_shaped`: 논문 reward를 기본으로 유지하되, 수평 접근/하강/착륙 보너스를 학습용 shaping으로 추가했다.
- curriculum: 느린 플랫폼, 가까운 시작점에서 시작했다.
- BC + RL: pure RL만으로는 불안정해서, heuristic action을 모방하는 BC pretraining 후 SAC로 fine-tuning했다.

## 핵심 결과

{table_md(summary)}

## Task별 결과

{table_md(by_task) if not by_task.empty else 'No task-level result.'}

## 해석

1. Pure SAC는 단일 쉬운 경로에서도 deterministic 성공률 0%였다. 다만 학습 중 stochastic episode에서 성공이 한 번 관찰되어 완전 불가능은 아니었다.
2. BC + SAC를 적용하면 단일 직선 경로에서는 20 episode 평가 기준 100% 착륙 성공을 달성했다.
3. 단일 경로 학습 모델을 Group1 네 경로에 평가하면 50% 성공률이 나왔다.
4. Group1 네 경로를 함께 학습한 모델은 Group1에서 25% 성공률, unseen test에서는 0%였다.

따라서 결론은 “pitch/roll/thrust action 자체가 불가능하다”가 아니다. 현재 MuJoCo 단순화 환경에서는 pure exploration만으로 논문식 raw action을 안정적으로 학습하기 어렵고, BC/warm-start와 low-level cascade를 넣으면 일부 논문식 결과가 나온다. 다만 원논문처럼 Group1/Group2 전체에서 높은 성공률을 내기에는 아직 dynamics fidelity, curriculum, multi-seed 안정성이 부족하다.
"""
    (PACKAGE / "RAW_CASCADE_REPORT_KO.md").write_text(report, encoding="utf-8")

    figures = []
    for fig in sorted(FIGURES.glob("*.png")):
        figures.append(f'<figure><img src="figures/{fig.name}"><figcaption>{html.escape(fig.stem)}</figcaption></figure>')
    videos = []
    for gif in sorted(VIDEOS.glob("*.gif")):
        videos.append(f'<div class="card"><h3>{html.escape(gif.stem)}</h3><img src="videos/{gif.name}"></div>')
    html_text = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><title>Raw Cascade Reproduction</title>
<style>
body{{font-family:Arial,sans-serif;background:#f5f6f8;color:#1f2937;margin:0}}
main{{max-width:1180px;margin:0 auto;padding:26px}}
header{{background:white;border-bottom:1px solid #ddd;padding:26px 34px}}
.card,figure{{background:white;border:1px solid #ddd;border-radius:8px;padding:14px;margin:14px 0}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:14px}}
img{{width:100%;height:auto}} table{{border-collapse:collapse;width:100%;font-size:13px;background:white}}
th,td{{border:1px solid #ddd;padding:7px 8px;text-align:right}} th:first-child,td:first-child{{text-align:left}}
</style></head><body>
<header><h1>Raw Action Cascaded Controller 재현 추가 실험</h1>
<p>논문식 pitch/roll/yaw-rate/thrust action을 유지하고 low-level cascade + BC/RL로 재현 가능성을 다시 확인한 결과.</p>
<p><a href="RAW_CASCADE_REPORT_KO.md">보고서</a> | <a href="data/">CSV data</a> | <a href="videos/">GIF videos</a></p>
</header><main>
<h2>Summary</h2>{table_html(summary)}
<h2>Figures</h2><div class="grid">{''.join(figures)}</div>
<h2>Videos</h2><div class="grid">{''.join(videos)}</div>
<h2>Task-level Results</h2>{table_html(by_task) if not by_task.empty else ''}
</main></body></html>"""
    (PACKAGE / "index.html").write_text(html_text, encoding="utf-8")


def zip_package() -> None:
    zip_path = SRC / "raw_cascade_reproduction_package.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in PACKAGE.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(SRC))


def main() -> None:
    ensure_dirs()
    summary, by_task = build_summary()
    summary.to_csv(PACKAGE / "raw_cascade_summary.csv", index=False)
    by_task.to_csv(PACKAGE / "raw_cascade_by_task.csv", index=False)
    plot_learning()
    plot_summary(summary)
    plot_trajectory(SRC / "bc_line_v2" / "rollouts" / "sac_raw_cascade_success.csv", "single_line_success_trajectory")
    plot_trajectory(SRC / "bc_group1" / "rollouts" / "sac_raw_cascade_g1_success.csv", "group1_line_fast_success_trajectory")
    copy_assets()
    write_report(summary, by_task)
    zip_package()
    print(f"package={PACKAGE}")


if __name__ == "__main__":
    main()
