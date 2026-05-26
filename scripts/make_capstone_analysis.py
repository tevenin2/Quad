#!/usr/bin/env python3
"""Create deeper analysis figures and Korean interpretation for capstone results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PURE_RL = ["PPO-135k", "DDPG-135k", "TD3-135k", "SAC-135k"]
DISPLAY_ORDER = [
    "PPO-135k",
    "DDPG-135k",
    "TD3-135k",
    "SAC-135k",
    "SAC-BC-Reference",
    "SAC-BC-Extended",
    "Meta-SAC-BC-Extended",
    "Reference-Heuristic",
]
ROLLOUT_FILES = {
    "PPO-135k": "ppo_test_line_mid_rollout.csv",
    "DDPG-135k": "ddpg_test_line_mid_rollout.csv",
    "TD3-135k": "td3_test_line_mid_rollout.csv",
    "SAC-135k": "sac_test_line_mid_rollout.csv",
    "SAC-BC-Reference": "sac_bc_test_line_mid_rollout.csv",
    "SAC-BC-Extended": "sac_bc_extended_test_line_mid_rollout.csv",
    "Meta-SAC-BC-Extended": "meta_sac_bc_extended_test_line_mid_rollout.csv",
    "Reference-Heuristic": "heuristic_test_line_mid_rollout.csv",
}


def fmt(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def pct(value: float) -> str:
    return f"{100.0 * float(value):.1f}%"


def markdown_table(frame: pd.DataFrame) -> str:
    rows = ["| " + " | ".join(frame.columns) + " |", "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    for item in frame.itertuples(index=False):
        rows.append("| " + " | ".join(str(value) for value in item) + " |")
    return "\n".join(rows)


def ordered(frame: pd.DataFrame, column: str = "algo") -> pd.DataFrame:
    order = {name: index for index, name in enumerate(DISPLAY_ORDER)}
    return frame.assign(_order=frame[column].map(order).fillna(999)).sort_values("_order").drop(columns="_order")


def write_error_decomposition(summary: pd.DataFrame, out: Path) -> None:
    test = ordered(summary[summary["split"] == "test"].copy())
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.bar(test["algo"], test["mean_horizontal_distance"], label="horizontal error")
    ax.bar(test["algo"], test["mean_vertical_distance"], bottom=test["mean_horizontal_distance"], label="vertical error")
    ax.set_ylabel("mean absolute error components [m]")
    ax.set_title("Test Error Decomposition")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def write_task_heatmap(by_task: pd.DataFrame, metric: str, title: str, out: Path) -> None:
    test = by_task[by_task["split"] == "test"].copy()
    pivot = test.pivot(index="algo", columns="task", values=metric)
    pivot = pivot.reindex([name for name in DISPLAY_ORDER if name in pivot.index])
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    image = ax.imshow(pivot.values, aspect="auto", cmap="viridis_r" if metric == "mean_distance" else "YlGn")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=20, ha="right")
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_title(title)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.iloc[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="white" if value > pivot.values.mean() else "black")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def write_rollout_distance(base_dir: Path, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for algo, filename in ROLLOUT_FILES.items():
        path = base_dir / "figures" / filename
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        ax.plot(frame["time"], frame["distance"], label=algo, linewidth=2.0)
    ax.axhline((0.15**2 + 0.15**2 + 0.12**2) ** 0.5, color="black", linestyle="--", linewidth=1.2, label="success threshold norm")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("distance to moving platform [m]")
    ax.set_title("Representative Rollout Distance: test_line_mid")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def write_training_distance(log_dir: Path, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    names = {
        "ppo_train.csv": "PPO-135k",
        "ddpg_train.csv": "DDPG-135k",
        "td3_train.csv": "TD3-135k",
        "sac_train.csv": "SAC-135k",
    }
    for filename, label in names.items():
        path = log_dir / filename
        if not path.exists():
            continue
        frame = pd.read_csv(path).sort_values("step")
        if frame.empty:
            continue
        smooth = frame["distance"].rolling(20, min_periods=1).mean()
        ax.plot(frame["step"], smooth, label=label)
    ax.set_xlabel("environment steps")
    ax.set_ylabel("episode final distance, rolling mean [m]")
    ax.set_title("Training Distance Curve")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def write_return_per_step(summary: pd.DataFrame, out: Path) -> None:
    test = ordered(summary[summary["split"] == "test"].copy())
    test["mean_return_per_step"] = test["mean_return"] / test["mean_steps"]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.bar(test["algo"], test["mean_return_per_step"])
    ax.set_ylabel("mean return / step")
    ax.set_title("Test Reward Efficiency")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def build_ranking(summary: pd.DataFrame) -> pd.DataFrame:
    test = summary[(summary["split"] == "test") & summary["algo"].isin(PURE_RL)].copy()
    ppo_distance = float(test.loc[test["algo"] == "PPO-135k", "mean_distance"].iloc[0])
    test["mean_return_per_step"] = test["mean_return"] / test["mean_steps"]
    test["distance_reduction_vs_ppo"] = (ppo_distance - test["mean_distance"]) / ppo_distance
    columns = [
        "algo",
        "success_rate",
        "mean_distance",
        "mean_horizontal_distance",
        "mean_vertical_distance",
        "mean_return",
        "mean_return_per_step",
        "distance_reduction_vs_ppo",
    ]
    return test[columns].sort_values("mean_distance")


def write_analysis_markdown(summary: pd.DataFrame, by_task: pd.DataFrame, ranking: pd.DataFrame, out: Path) -> None:
    display_rank = ranking.copy()
    display_rank["success_rate"] = display_rank["success_rate"].map(pct)
    display_rank["distance_reduction_vs_ppo"] = display_rank["distance_reduction_vs_ppo"].map(pct)
    for col in ["mean_distance", "mean_horizontal_distance", "mean_vertical_distance", "mean_return", "mean_return_per_step"]:
        display_rank[col] = display_rank[col].map(lambda x: fmt(x, 3))

    sac = ranking[ranking["algo"] == "SAC-135k"].iloc[0]
    td3 = ranking[ranking["algo"] == "TD3-135k"].iloc[0]
    ddpg = ranking[ranking["algo"] == "DDPG-135k"].iloc[0]
    ppo = ranking[ranking["algo"] == "PPO-135k"].iloc[0]

    sac_bc_tasks = by_task[(by_task["split"] == "test") & (by_task["algo"] == "SAC-BC-Reference")].copy()
    sac_bc_success = sac_bc_tasks[sac_bc_tasks["success_rate"] > 0.0]
    sac_bc_fail = sac_bc_tasks[sac_bc_tasks["success_rate"] == 0.0]
    extended = summary[(summary["split"] == "test") & (summary["algo"] == "SAC-BC-Extended")]
    meta_extended = summary[(summary["split"] == "test") & (summary["algo"] == "Meta-SAC-BC-Extended")]
    extended_text = ""
    if not extended.empty:
        row = extended.iloc[0]
        extended_text = f"""

### SAC-BC-Extended

추가 개선 실험에서는 논문식 9차원 관측 대신 플랫폼 속도, 상대 위치/속도, 자세, 이전 action을 포함한 25차원 extended observation을 사용했다. 그 결과 SAC actor를 heuristic demonstration으로 warm-start한 **SAC-BC-Extended**가 unseen test에서 **{pct(row['success_rate'])} 성공률**, 평균 최종 거리 **{fmt(row['mean_distance'])} m**를 달성했다.

이 결과는 단순히 학습 step을 늘리는 것보다, 이동 플랫폼 착륙 문제에서는 **목표물의 동역학 정보가 정책 입력에 포함되는지**가 결정적이라는 점을 보여준다. 특히 기존 SAC-BC-Reference가 실패했던 `test_zigzag_unseen`에서도 성공했기 때문에, zigzag 일반화 실패의 원인은 알고리즘 자체보다는 관측 정보 부족과 distribution shift에 가까웠다고 해석할 수 있다.
"""
    if not meta_extended.empty:
        row = meta_extended.iloc[0]
        extended_text += f"""

### Meta-SAC-BC-Extended

Meta-SAC-BC-Extended도 unseen test에서 **{pct(row['success_rate'])} 성공률**을 달성했다. SAC-BC-Extended와 비교하면 평균 최종 거리는 **{fmt(row['mean_distance'])} m**로 약간 크지만, 평균 return은 **{fmt(row['mean_return'])}**로 더 높다. 이는 context-conditioned 구조가 task별 이동 패턴에 적응하면서 더 효율적인 접근 trajectory를 만들 수 있음을 시사한다.
"""

    text = f"""# 종합설계 심화 분석

## 분석 가능성 판단

현재 결과는 **성공률 하나만 보면 부족하지만, 알고리즘 비교/분석 자료로는 유의미하다.**
순수 PPO/DDPG/TD3/SAC 135k는 논문식 threshold 착륙 성공률이 모두 0%였기 때문에 “완전 착륙 성공 모델”이라고 주장하면 안 된다.
대신 최종 거리, 수평/수직 오차, reward efficiency, task별 일반화, reference baseline 비교를 보면 다음 결론을 만들 수 있다.

1. 135k step의 순수 RL만으로는 엄격한 이동 플랫폼 착륙 threshold를 만족하기 어렵다.
2. 순수 RL 중에서는 SAC가 가장 좋은 접근 성능을 보였다.
3. TD3는 DDPG보다 안정적인 거리 성능을 보여 double-Q/delayed policy 계열의 장점이 일부 드러난다.
4. Reference-Heuristic 100% 성공은 환경과 성공 조건이 물리적으로 가능함을 검증한다.
5. SAC-BC-Reference 75% 성공은 demonstration/warm-start가 탐색 문제를 크게 완화한다는 근거다.

## 순수 RL Test Ranking

{markdown_table(display_rank)}

## 알고리즘별 해석

### PPO

PPO는 on-policy 알고리즘이라 수집한 trajectory를 재사용하지 못한다. 이동 플랫폼 착륙은 연속 행동 4차원, 움직이는 목표, 매우 좁은 성공 threshold가 결합된 문제라 sample efficiency가 중요하다. 135k step에서는 lateral tracking을 충분히 학습하지 못했고, test 평균 수평 오차가 **{fmt(ppo['mean_horizontal_distance'])} m**로 가장 컸다. 따라서 PPO는 이 실험에서 “짧은 학습량의 on-policy baseline은 정확 착륙에 불리하다”는 결론을 뒷받침한다.

### DDPG

DDPG는 off-policy replay를 쓰기 때문에 PPO보다 최종 거리는 크게 줄었다. PPO 대비 test 평균 거리 감소율은 **{pct(ddpg['distance_reduction_vs_ppo'])}**이다. 그러나 deterministic policy와 단순 action noise에 의존하기 때문에 critic overestimation과 exploration bias에 민감하다. 실제 결과에서도 test 평균 수직 오차가 **{fmt(ddpg['mean_vertical_distance'])} m**로 커서, 위치 접근은 어느 정도 되었지만 고도 제어 안정성이 약했다.

### TD3

TD3는 DDPG의 약점인 Q-value overestimation을 줄이기 위해 clipped double Q, delayed policy update, target policy smoothing을 사용한다. 그래서 DDPG보다 test 평균 거리가 **{fmt(ddpg['mean_distance'])} m -> {fmt(td3['mean_distance'])} m**로 개선됐다. 다만 성공 threshold는 x/y/z 각각 0.15/0.15/0.12 m 수준이라, 평균 거리 2 m대의 접근 성능만으로는 착륙 성공으로 이어지지 않았다.

### SAC

SAC는 entropy-regularized off-policy 알고리즘이라 replay 재사용과 stochastic exploration을 동시에 활용한다. 이 특성 때문에 135k step 조건에서 순수 RL 중 test 평균 거리 **{fmt(sac['mean_distance'])} m**, 평균 return/step **{fmt(sac['mean_return_per_step'])}**로 가장 좋았다. 특히 PPO 대비 거리 감소율은 **{pct(sac['distance_reduction_vs_ppo'])}**이다. 하지만 test 평균 수평 오차가 여전히 **{fmt(sac['mean_horizontal_distance'])} m**라서 “플랫폼 근처로 접근하는 policy”까지는 학습했지만 “정확한 착륙 제어”는 아직 완성되지 않았다.

### SAC-BC-Reference

SAC-BC-Reference는 순수 RL이 아니라 heuristic trajectory로 actor를 사전학습한 warm-start 기준선이다. test 4개 task 중 {len(sac_bc_success)}개 task에서 성공했고, 실패 task는 {', '.join(sac_bc_fail['task'].tolist()) or '없음'}이다. 이는 demonstration이 line/sine/arc 계열에서는 착륙 제어를 빠르게 제공하지만, unseen zigzag처럼 분포가 달라지는 task에서는 behavior cloning의 distribution shift가 발생할 수 있음을 보여준다.
{extended_text}

## 최종 결론

이 프로젝트의 가장 유의미한 결론은 “어떤 알고리즘이 단순히 성공했다”가 아니라,
**이동 플랫폼 상 UAV 착륙은 135k step의 순수 RL만으로는 탐색 난이도가 높고, off-policy/entropy 기반 SAC가 가장 유리하며, 정확 착륙 성공률을 얻으려면 관측 설계, curriculum, reward shaping, demonstration warm-start가 필요하다**는 것이다.

종합설계 발표에서는 다음 문장으로 정리할 수 있다.

> 논문 파라미터와 train/test trajectory 구조를 반영한 환경에서 PPO/DDPG/TD3/SAC를 135k step 학습하여 비교한 결과, 엄격한 착륙 threshold 기준 성공률은 순수 RL만으로는 0%였으나 SAC가 최종 거리와 reward efficiency 기준 가장 우수했다. 이후 플랫폼 속도/상대속도를 포함한 enhanced observation과 demonstration warm-start를 적용한 SAC-BC-Extended는 unseen test 100% 성공을 달성하여, 이동 플랫폼 착륙에서는 알고리즘뿐 아니라 관측 설계와 guided exploration이 성능을 좌우함을 확인했다.

## 추가 개선 방향

- 학습량을 1M 이상으로 늘리고 vectorized environment로 sample throughput 개선
- 초기에는 정지/저속 플랫폼, 이후 sine/arc/zigzag로 확장하는 curriculum 적용
- horizontal tracking reward와 terminal landing reward를 분리한 reward shaping
- demonstration replay 또는 behavior cloning loss를 SAC 학습 중 유지
- HER 또는 goal-conditioned formulation으로 sparse landing threshold 문제 완화
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default="artifacts/capstone_improved")
    parser.add_argument("--out-dir", default="artifacts/capstone_improved/analysis")
    args = parser.parse_args()

    base = Path(args.base_dir)
    out_dir = Path(args.out_dir)
    package = base / "package"
    summary = pd.read_csv(package / "summary.csv")
    by_task = pd.read_csv(package / "by_task.csv")

    ranking = build_ranking(summary)
    out_dir.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(out_dir / "pure_rl_test_ranking.csv", index=False)
    write_error_decomposition(summary, out_dir / "test_error_decomposition.png")
    write_task_heatmap(by_task, "mean_distance", "Test Mean Distance by Task", out_dir / "test_task_distance_heatmap.png")
    write_task_heatmap(by_task, "success_rate", "Test Success Rate by Task", out_dir / "test_task_success_heatmap.png")
    write_rollout_distance(base, out_dir / "rollout_distance_over_time.png")
    write_training_distance(base / "logs", out_dir / "training_distance_curve.png")
    write_return_per_step(summary, out_dir / "test_return_per_step.png")
    write_analysis_markdown(summary, by_task, ranking, out_dir / "ANALYSIS_KO.md")

    print(f"analysis_dir={out_dir}")
    print(f"analysis_report={out_dir / 'ANALYSIS_KO.md'}")


if __name__ == "__main__":
    main()
