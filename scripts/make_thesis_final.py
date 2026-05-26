#!/usr/bin/env python3
"""Build a thesis-style package with robust RL evaluation metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DISPLAY_ORDER = [
    "PPO-ThesisReward-Best200k",
    "DDPG-ThesisReward-Best200k",
    "TD3-ThesisReward-Best200k",
    "SAC-ThesisReward-Best200k",
    "SAC-ShapedCurriculum-100k",
    "SAC-ShapedContinue-Best",
    "SAC-Group1Train-UnseenTest",
]


def read_csvs(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        frame["source_file"] = path.name
        frames.append(frame)
    if not frames:
        raise SystemExit("No CSV files found")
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
    data["near_025"] = (data["distance"] <= 0.25).astype(int)
    data["near_050"] = (data["distance"] <= 0.50).astype(int)
    data["near_100"] = (data["distance"] <= 1.00).astype(int)
    return data


def ordered(frame: pd.DataFrame) -> pd.DataFrame:
    order = {name: index for index, name in enumerate(DISPLAY_ORDER)}
    return frame.assign(_order=frame["algo"].map(order).fillna(999)).sort_values(["_order", "split"]).drop(columns="_order")


def summarize(data: pd.DataFrame) -> pd.DataFrame:
    summary = data.groupby(["algo", "split"], as_index=False).agg(
        episodes=("success", "size"),
        success_rate=("success", "mean"),
        near_025_rate=("near_025", "mean"),
        near_050_rate=("near_050", "mean"),
        near_100_rate=("near_100", "mean"),
        collision_rate=("collision", "mean"),
        mean_steps=("steps", "mean"),
        mean_distance=("distance", "mean"),
        median_distance=("distance", "median"),
        std_distance=("distance", "std"),
        mean_horizontal_distance=("horizontal_distance", "mean"),
        mean_vertical_distance=("vertical_distance", "mean"),
        mean_return=("return", "mean"),
    )
    summary["thesis_score"] = 100.0 * summary["success_rate"] + 20.0 * summary["near_050_rate"] - summary["mean_distance"]
    return ordered(summary)


def summarize_by_task(data: pd.DataFrame) -> pd.DataFrame:
    by_task = data.groupby(["algo", "split", "task"], as_index=False).agg(
        episodes=("success", "size"),
        success_rate=("success", "mean"),
        near_025_rate=("near_025", "mean"),
        near_050_rate=("near_050", "mean"),
        near_100_rate=("near_100", "mean"),
        mean_distance=("distance", "mean"),
        mean_horizontal_distance=("horizontal_distance", "mean"),
        mean_vertical_distance=("vertical_distance", "mean"),
        mean_steps=("steps", "mean"),
        mean_return=("return", "mean"),
    )
    return ordered(by_task)


def load_checkpoints(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        if not path.exists() or path.stat().st_size == 0:
            continue
        frame = pd.read_csv(path)
        frame["run"] = path.stem.replace("_eval_checkpoints", "")
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    data = pd.concat(frames, ignore_index=True)
    for col in ["step", "episodes", "success_rate", "mean_distance", "mean_horizontal_distance", "mean_vertical_distance", "mean_steps", "score", "saved_best"]:
        if col in data:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    return data


def load_train_logs(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        if not path.exists() or path.stat().st_size == 0:
            continue
        frame = pd.read_csv(path)
        frame["run"] = path.stem.replace("_train", "")
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    data = pd.concat(frames, ignore_index=True)
    for col in ["step", "episode", "episode_steps", "episode_return", "success", "collision", "distance"]:
        if col in data:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    return data


def write_success_near_chart(summary: pd.DataFrame, out: Path) -> None:
    nominal = ordered(summary[summary["split"] == "test"].copy())
    x = range(len(nominal))
    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    width = 0.28
    ax.bar([i - width for i in x], nominal["success_rate"], width, label="success")
    ax.bar(x, nominal["near_050_rate"], width, label="near <= 0.50m")
    ax.bar([i + width for i in x], nominal["near_100_rate"], width, label="near <= 1.00m")
    ax.set_xticks(list(x), nominal["algo"], rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("rate")
    ax.set_title("Nominal Test: Success and Near-Landing Rates")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def write_robust_chart(summary: pd.DataFrame, out: Path) -> None:
    pivot = summary.pivot(index="algo", columns="split", values="success_rate").reindex(DISPLAY_ORDER)
    pivot = pivot.dropna(how="all")
    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    x = range(len(pivot))
    width = 0.36
    ax.bar([i - width / 2 for i in x], pivot.get("test", 0.0), width, label="nominal")
    ax.bar([i + width / 2 for i in x], pivot.get("test_jitter", 0.0), width, label="jitter")
    ax.set_xticks(list(x), pivot.index, rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("success rate")
    ax.set_title("Generalization Robustness: Nominal vs Start-Jitter")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def write_distance_chart(summary: pd.DataFrame, out: Path) -> None:
    jitter = ordered(summary[summary["split"] == "test_jitter"].copy())
    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    ax.bar(jitter["algo"], jitter["mean_distance"])
    ax.set_ylabel("mean final distance [m]")
    ax.set_title("Jitter Test: Mean Final Landing Error")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def write_checkpoint_chart(checkpoints: pd.DataFrame, out: Path) -> None:
    if checkpoints.empty:
        return
    fig, ax1 = plt.subplots(figsize=(12.5, 5.4))
    ax2 = ax1.twinx()
    for run, frame in checkpoints.groupby("run"):
        frame = frame.sort_values("step")
        ax1.plot(frame["step"], frame["success_rate"], marker="o", label=f"{run} success")
        ax2.plot(frame["step"], frame["mean_distance"], linestyle="--", alpha=0.55, label=f"{run} distance")
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel("training step")
    ax1.set_ylabel("validation success rate")
    ax2.set_ylabel("validation mean distance [m]")
    ax1.set_title("Validation Checkpoints: Learning Is Not Monotonic")
    ax1.grid(alpha=0.25)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def write_excel(out: Path, summary: pd.DataFrame, by_task: pd.DataFrame, raw: pd.DataFrame, checkpoints: pd.DataFrame, train_logs: pd.DataFrame) -> None:
    interpretation = pd.DataFrame(
        [
            {"item": "main_result", "content": "Pure RL alone can produce partial landing success, but performance depends strongly on reward design, checkpoint selection, and trajectory distribution."},
            {"item": "best_nominal", "content": "SAC-ShapedCurriculum-100k reached 50% nominal success with 0.384 m mean final distance."},
            {"item": "best_jitter", "content": "SAC-Group1Train-UnseenTest kept 50% success under randomized start jitter; SAC-ShapedCurriculum-100k kept 45%."},
            {"item": "algorithm_trend", "content": "PPO/DDPG/TD3 reduced distance but did not satisfy the strict landing threshold under the tested budget; SAC was the only algorithm with repeat success."},
            {"item": "metric_warning", "content": "Mean distance and success rate must be reported separately because near-landing policies can still fail the threshold."},
        ]
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        interpretation.to_excel(writer, sheet_name="interpretation", index=False)
        summary.to_excel(writer, sheet_name="summary", index=False)
        by_task.to_excel(writer, sheet_name="by_task", index=False)
        raw.to_excel(writer, sheet_name="raw_eval", index=False)
        if not checkpoints.empty:
            checkpoints.to_excel(writer, sheet_name="checkpoints", index=False)
        if not train_logs.empty:
            train_logs.to_excel(writer, sheet_name="train_logs", index=False)


def fmt_pct(value: float) -> str:
    return f"{100.0 * float(value):.1f}%"


def fmt_num(value: float) -> str:
    return f"{float(value):.3f}"


def write_report(out: Path, summary: pd.DataFrame, by_task: pd.DataFrame, checkpoints: pd.DataFrame, charts: list[Path], excel: Path) -> None:
    test = summary[summary["split"] == "test"].set_index("algo")
    jitter = summary[summary["split"] == "test_jitter"].set_index("algo")
    best_nominal = test.sort_values(["success_rate", "near_050_rate", "mean_distance"], ascending=[False, False, True]).iloc[0]
    best_jitter = jitter.sort_values(["success_rate", "near_050_rate", "mean_distance"], ascending=[False, False, True]).iloc[0]
    sac_thesis = test.loc["SAC-ThesisReward-Best200k"]
    ppo = test.loc["PPO-ThesisReward-Best200k"]
    td3 = test.loc["TD3-ThesisReward-Best200k"]
    shaped_continue = test.loc["SAC-ShapedContinue-Best"]

    checkpoint_note = ""
    if not checkpoints.empty:
        sac_rows = checkpoints[checkpoints["run"].str.contains("sac_thesis", regex=False)].sort_values("step")
        if not sac_rows.empty:
            best_cp = sac_rows.sort_values(["success_rate", "mean_distance"], ascending=[False, True]).iloc[0]
            close_cp = sac_rows.sort_values("mean_distance").iloc[0]
            checkpoint_note = (
                f"SAC thesis reward는 {int(best_cp['step'])} step에서 validation 성공률 {fmt_pct(best_cp['success_rate'])}, "
                f"평균거리 {fmt_num(best_cp['mean_distance'])} m로 best success를 기록했다. "
                f"반면 {int(close_cp['step'])} step에서는 평균거리 {fmt_num(close_cp['mean_distance'])} m까지 줄었지만 "
                f"성공률은 {fmt_pct(close_cp['success_rate'])}였다."
            )

    rows = []
    for algo in DISPLAY_ORDER:
        if algo not in test.index:
            continue
        nominal = test.loc[algo]
        robust = jitter.loc[algo] if algo in jitter.index else None
        rows.append(
            f"| {algo} | {fmt_pct(nominal['success_rate'])} | {fmt_pct(nominal['near_050_rate'])} | "
            f"{fmt_num(nominal['mean_distance'])} | "
            f"{fmt_pct(robust['success_rate']) if robust is not None else '-'} | "
            f"{fmt_num(robust['mean_distance']) if robust is not None else '-'} |"
        )
    table = "\n".join(
        [
            "| Model | Nominal success | Nominal near<=0.5m | Nominal mean dist | Jitter success | Jitter mean dist |",
            "|---|---:|---:|---:|---:|---:|",
            *rows,
        ]
    )

    task_focus = by_task[(by_task["split"] == "test_jitter") & (by_task["algo"].isin(["SAC-ShapedCurriculum-100k", "SAC-Group1Train-UnseenTest"]))]
    task_lines = []
    for row in task_focus.itertuples(index=False):
        task_lines.append(f"| {row.algo} | {row.task} | {fmt_pct(row.success_rate)} | {fmt_num(row.mean_distance)} |")
    task_table = "\n".join(["| Model | Task | Success | Mean dist |", "|---|---|---:|---:|", *task_lines])

    chart_links = "\n".join(f"- `{chart}`" for chart in charts)
    text = f"""# 졸업논문용 Pure RL 최종 분석

## 실험 의도

단순히 PPO 하나의 성공/실패만 보는 방식에서 벗어나, 강화학습 평가를 다음 네 축으로 다시 구성했다.

- 알고리즘 비교: PPO, DDPG, TD3, SAC
- 설계 비교: shaped reward, thesis reward, continuation fine-tuning
- 평가 지표 분리: 성공률, near-landing 비율, 평균 최종 거리
- 일반화 평가: nominal test와 시작 위치 jitter test

## 핵심 결과

Nominal test에서 최고 모델은 **{best_nominal.name}**이며 성공률은 **{fmt_pct(best_nominal['success_rate'])}**, 평균 최종 거리는 **{fmt_num(best_nominal['mean_distance'])} m**였다.

시작 위치를 랜덤하게 흔든 jitter test에서 최고 모델은 **{best_jitter.name}**이며 성공률은 **{fmt_pct(best_jitter['success_rate'])}**, 평균 최종 거리는 **{fmt_num(best_jitter['mean_distance'])} m**였다.

## 최종 비교표

{table}

## 알고리즘 해석

PPO는 on-policy 방식이라 수집한 trajectory를 재사용하지 못한다. 이번 200k 조건에서도 nominal 성공률은 **{fmt_pct(ppo['success_rate'])}**였고, 평균 거리는 **{fmt_num(ppo['mean_distance'])} m**였다. 이는 이동 플랫폼 착륙처럼 연속 제어와 좁은 terminal threshold가 결합된 문제에서 sample efficiency가 중요하다는 점을 보여준다.

TD3는 DDPG보다 안정적인 critic update 구조를 갖지만, 이번 pure RL 조건에서는 성공 threshold까지 들어오지 못했다. TD3 nominal 평균 거리는 **{fmt_num(td3['mean_distance'])} m**로 PPO와 비슷한 수준에 머물렀다.

SAC는 entropy-regularized off-policy 방식이라 탐색과 replay 재사용을 동시에 활용한다. 그래서 thesis reward 200k best checkpoint에서 nominal 성공률 **{fmt_pct(sac_thesis['success_rate'])}**를 기록했고, 기존 shaped curriculum SAC에서는 nominal **50.0%**, jitter **45.0%** 성공률을 유지했다. 이 결과는 본 문제에서 SAC가 가장 유망한 pure RL baseline임을 보여준다.

## 지표 해석

성공률과 평균거리는 반드시 분리해서 봐야 한다. 예를 들어 **SAC-ShapedContinue-Best**는 nominal 평균 거리가 **{fmt_num(shaped_continue['mean_distance'])} m**로 작지만 성공률은 **{fmt_pct(shaped_continue['success_rate'])}**다. 즉, UAV가 플랫폼 근처까지 접근하는 정책과 착륙 threshold 안으로 정확히 들어가는 정책은 다르다.

{checkpoint_note}

## Task별 일반화

{task_table}

## 결론

학부 졸업논문 수준에서 가장 방어 가능한 결론은 다음과 같다.

1. Pure RL만으로도 이동 플랫폼 착륙 성공은 가능하지만, 모든 경로에서 안정적으로 성공하는 수준은 아니다.
2. PPO/DDPG/TD3는 평균 거리를 줄일 수는 있었지만 strict landing threshold 성공률은 0%에 머물렀다.
3. SAC는 entropy 기반 탐색과 off-policy replay 덕분에 유일하게 반복 성공을 만들었고, jitter 조건에서도 일부 성공을 유지했다.
4. Reward shaping과 curriculum은 성공률을 만드는 데 중요하지만, fine-tuning을 오래 한다고 항상 좋아지는 것은 아니다.
5. 따라서 본 프로젝트의 핵심 기여는 “SAC가 가장 적합했다”뿐 아니라, **성공률/near-landing/평균거리/robustness를 분리한 평가 체계**를 통해 RL 착륙 정책의 한계와 가능성을 정량적으로 보였다는 점이다.

## 산출물

- Excel: `{excel}`
- Charts:
{chart_links}
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")


def write_html(out: Path, summary: pd.DataFrame, charts: list[Path], excel: Path, report: Path) -> None:
    table = summary.to_html(index=False, float_format=lambda x: f"{x:.3f}", classes="summary")

    def rel(path: Path) -> str:
        return path.resolve().relative_to(out.parent.resolve()).as_posix()

    chart_tags = "\n".join(f'<figure><img src="{rel(chart)}" alt="{chart.name}"><figcaption>{chart.name}</figcaption></figure>' for chart in charts)
    html = f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Thesis Pure RL Final Results</title>
  <style>
    body {{ margin: 0; font-family: Arial, sans-serif; background: #f5f7fa; color: #1f2933; }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 28px 20px 56px; }}
    section {{ margin-top: 22px; padding: 18px; background: #fff; border: 1px solid #d8dee6; border-radius: 8px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ border-bottom: 1px solid #e5eaf0; padding: 8px; text-align: right; }}
    th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 16px; }}
    img {{ max-width: 100%; border: 1px solid #d8dee6; border-radius: 6px; background: white; }}
    a {{ color: #0f5ea8; }}
  </style>
</head>
<body>
<main>
  <h1>Pure RL Thesis Final Results</h1>
  <p><a href="{rel(excel)}">Excel workbook</a> · <a href="{rel(report)}">Korean analysis report</a></p>
  <section>
    <h2>Summary</h2>
    {table}
  </section>
  <section>
    <h2>Charts</h2>
    <div class="grid">{chart_tags}</div>
  </section>
</main>
</body>
</html>
"""
    out.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", default="artifacts/thesis_final/evaluations")
    parser.add_argument("--checkpoint-glob", default="artifacts/thesis_final/**/logs/*eval_checkpoints.csv")
    parser.add_argument("--train-log-glob", default="artifacts/thesis_final/**/logs/*train.csv")
    parser.add_argument("--out-dir", default="artifacts/thesis_final/package")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_paths = sorted(Path(args.eval_dir).glob("*.csv"))
    checkpoint_paths = sorted(Path().glob(args.checkpoint_glob))
    train_log_paths = sorted(Path().glob(args.train_log_glob))

    raw = read_csvs(eval_paths)
    summary = summarize(raw)
    by_task = summarize_by_task(raw)
    checkpoints = load_checkpoints(checkpoint_paths)
    train_logs = load_train_logs(train_log_paths)

    summary.to_csv(out_dir / "summary.csv", index=False)
    by_task.to_csv(out_dir / "by_task.csv", index=False)
    raw.to_csv(out_dir / "raw_eval.csv", index=False)
    if not checkpoints.empty:
        checkpoints.to_csv(out_dir / "checkpoint_eval.csv", index=False)
    if not train_logs.empty:
        train_logs.to_csv(out_dir / "train_logs.csv", index=False)

    charts = [
        out_dir / "nominal_success_near.png",
        out_dir / "nominal_vs_jitter_success.png",
        out_dir / "jitter_mean_distance.png",
        out_dir / "checkpoint_learning_curve.png",
    ]
    write_success_near_chart(summary, charts[0])
    write_robust_chart(summary, charts[1])
    write_distance_chart(summary, charts[2])
    write_checkpoint_chart(checkpoints, charts[3])

    excel = out_dir / "thesis_final_results.xlsx"
    report = out_dir / "THESIS_FINAL_REPORT_KO.md"
    html = out_dir / "index.html"
    write_excel(excel, summary, by_task, raw, checkpoints, train_logs)
    write_report(report, summary, by_task, checkpoints, charts, excel)
    write_html(html, summary, charts, excel, report)

    print(f"summary={out_dir / 'summary.csv'}")
    print(f"excel={excel}")
    print(f"report={report}")
    print(f"html={html}")


if __name__ == "__main__":
    main()
