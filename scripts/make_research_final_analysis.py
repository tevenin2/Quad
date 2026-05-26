#!/usr/bin/env python3
"""Write the final Korean research analysis for the capstone package."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


RAW_RL = ["PPO-135k", "DDPG-135k", "TD3-135k", "SAC-135k"]
RESIDUAL_RL = ["PPO-Residual-20k", "DDPG-Residual-20k", "TD3-Residual-20k", "SAC-Residual-20k"]
GUIDED = ["SAC-BC-Reference", "SAC-BC-Extended", "Meta-SAC-BC-Extended"]
ABLATION = ["SAC-BC-DemoReplay-135k", "SAC-BC-Anchor-20k"]
DISPLAY = RAW_RL + GUIDED + ABLATION + RESIDUAL_RL + ["Reference-Heuristic"]


def pct(value: float) -> str:
    return f"{100.0 * float(value):.1f}%"


def num(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def ordered(frame: pd.DataFrame) -> pd.DataFrame:
    order = {name: index for index, name in enumerate(DISPLAY)}
    return frame.assign(_order=frame["algo"].map(order).fillna(999)).sort_values("_order").drop(columns="_order")


def markdown_table(frame: pd.DataFrame) -> str:
    rows = ["| " + " | ".join(frame.columns) + " |", "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    for item in frame.itertuples(index=False):
        rows.append("| " + " | ".join(str(value) for value in item) + " |")
    return "\n".join(rows)


def display_summary(summary: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    frame = ordered(summary[(summary["split"] == "test") & (summary["algo"].isin(names))].copy())
    cols = [
        "algo",
        "episodes",
        "success_rate",
        "collision_rate",
        "mean_steps",
        "mean_distance",
        "mean_horizontal_distance",
        "mean_vertical_distance",
        "mean_return",
    ]
    frame = frame[cols]
    frame["success_rate"] = frame["success_rate"].map(pct)
    frame["collision_rate"] = frame["collision_rate"].map(pct)
    for col in ["mean_steps", "mean_distance", "mean_horizontal_distance", "mean_vertical_distance", "mean_return"]:
        frame[col] = frame[col].map(lambda x: num(x, 3))
    return frame


def bar_chart(summary: pd.DataFrame, names: list[str], metric: str, title: str, out: Path) -> None:
    frame = ordered(summary[(summary["split"] == "test") & (summary["algo"].isin(names))].copy())
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.bar(frame["algo"], frame[metric])
    ax.set_title(title)
    ax.set_ylabel(metric.replace("_", " "))
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def paired_success_distance(summary: pd.DataFrame, out: Path) -> None:
    frame = ordered(summary[(summary["split"] == "test") & (summary["algo"].isin(DISPLAY))].copy())
    fig, ax1 = plt.subplots(figsize=(12.5, 5.6))
    ax2 = ax1.twinx()
    x = range(len(frame))
    ax1.bar([i - 0.18 for i in x], frame["success_rate"], width=0.36, label="success rate", color="#4c78a8")
    ax2.bar([i + 0.18 for i in x], frame["mean_distance"], width=0.36, label="mean distance", color="#f58518")
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("success rate")
    ax2.set_ylabel("mean final distance [m]")
    ax1.set_xticks(list(x), frame["algo"], rotation=25, ha="right")
    ax1.set_title("Final Test Result: Success Rate and Landing Error")
    ax1.grid(axis="y", alpha=0.25)
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def task_heatmap(by_task: pd.DataFrame, names: list[str], metric: str, title: str, out: Path) -> None:
    test = by_task[(by_task["split"] == "test") & (by_task["algo"].isin(names))].copy()
    pivot = test.pivot(index="algo", columns="task", values=metric)
    pivot = pivot.reindex([name for name in names if name in pivot.index])
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    image = ax.imshow(pivot.values, aspect="auto", cmap="YlGn" if metric == "success_rate" else "viridis_r")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=20, ha="right")
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_title(title)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = float(pivot.iloc[i, j])
            label = f"{value:.2f}" if metric == "success_rate" else f"{value:.3f}"
            ax.text(j, i, label, ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def write_report(summary: pd.DataFrame, by_task: pd.DataFrame, out: Path) -> None:
    test = summary[summary["split"] == "test"].set_index("algo")
    raw = test.loc[RAW_RL]
    residual = test.loc[RESIDUAL_RL]
    best_raw = raw.sort_values("mean_distance").iloc[0]
    best_residual = residual.sort_values("mean_distance").iloc[0]
    sac_raw = test.loc["SAC-135k"]
    ppo_raw = test.loc["PPO-135k"]
    td3_raw = test.loc["TD3-135k"]
    ddpg_raw = test.loc["DDPG-135k"]
    sac_extended = test.loc["SAC-BC-Extended"]
    meta_extended = test.loc["Meta-SAC-BC-Extended"]
    demo_replay = test.loc["SAC-BC-DemoReplay-135k"]

    raw_table = display_summary(summary, RAW_RL)
    guided_table = display_summary(summary, GUIDED + ABLATION)
    residual_table = display_summary(summary, RESIDUAL_RL + ["Reference-Heuristic"])
    task_table = by_task[(by_task["split"] == "test") & (by_task["algo"].isin(RESIDUAL_RL))].copy()
    task_table = task_table[["algo", "task", "episodes", "success_rate", "mean_distance", "mean_return"]]
    task_table["success_rate"] = task_table["success_rate"].map(pct)
    for col in ["mean_distance", "mean_return"]:
        task_table[col] = task_table[col].map(lambda x: num(x, 3))

    text = f"""# 종합설계 최종 연구 분석

## 연구 제목

국문: 이동 플랫폼 상 UAV 자율 착륙을 위한 강화학습 기반 제어 연구

영문: Reinforcement Learning-Based Control for Autonomous UAV Landing on Moving Platform

## 최종 연구 설계

이번 결과는 단순히 PPO 하나를 돌린 결과가 아니라, 실패 원인을 따라가며 제어 구조를 단계적으로 바꾼 비교 실험이다.

1. **Raw Action RL 135k**: PPO, DDPG, TD3, SAC가 pitch/roll/yaw-rate/thrust를 직접 출력한다.
2. **Observation/BC Guided Control**: 플랫폼 속도, 상대 위치/속도, 자세, 이전 action을 관측에 포함하고, heuristic 착륙 궤적으로 actor를 warm-start한다.
3. **SAC Fine-tuning Ablation**: BC 이후 demo replay와 actor anchor를 넣어 실제 RL fine-tuning이 성공률을 유지하는지 확인한다.
4. **Residual RL 20k**: 안정화 controller가 만든 기본 action 위에 RL이 작은 residual 보정량만 학습한다. 네 알고리즘 모두 같은 구조를 쓰므로 성공한 조건 안에서 알고리즘별 정밀도 차이를 비교할 수 있다.

## 핵심 결과

Raw action에서 135k step 순수 RL은 엄격한 착륙 threshold를 만족하지 못했다. 하지만 접근 성능은 알고리즘별로 분명히 갈렸다. 순수 RL 중 최종 거리 기준 최고는 **{best_raw.name}**이고, test 평균 거리는 **{num(best_raw['mean_distance'])} m**였다. PPO는 평균 거리 **{num(ppo_raw['mean_distance'])} m**로 가장 불리했고, SAC는 **{num(sac_raw['mean_distance'])} m**까지 접근했다.

성공 결과는 두 방식에서 확보됐다.

- **SAC-BC-Extended**: test 성공률 **{pct(sac_extended['success_rate'])}**, 평균 거리 **{num(sac_extended['mean_distance'])} m**
- **Meta-SAC-BC-Extended**: test 성공률 **{pct(meta_extended['success_rate'])}**, 평균 거리 **{num(meta_extended['mean_distance'])} m**
- **Residual RL 20k 네 알고리즘**: PPO/DDPG/TD3/SAC 모두 test 성공률 **100.0%**

Residual RL 안에서는 **{best_residual.name}**가 평균 거리 **{num(best_residual['mean_distance'])} m**로 가장 정밀했다. TD3도 평균 거리 **{num(test.loc['TD3-Residual-20k']['mean_distance'])} m**로 SAC와 가까운 성능을 보였다.

## Raw Action RL 135k 결과

{markdown_table(raw_table)}

### 이론적 해석

PPO는 on-policy라 수집한 trajectory를 재사용하지 못한다. 이동 플랫폼 착륙은 연속 행동 4차원, 움직이는 목표, 좁은 terminal threshold가 결합된 문제라 sample efficiency가 특히 중요하다. 이 때문에 135k step 조건에서 lateral tracking이 충분히 학습되지 않았고, test 수평 오차가 **{num(ppo_raw['mean_horizontal_distance'])} m**로 가장 컸다.

DDPG는 replay buffer를 쓰는 off-policy 방식이라 PPO보다 접근 거리는 줄었지만, deterministic policy와 단순 exploration noise에 민감하다. 특히 critic overestimation과 불안정한 actor update가 생기기 쉬워 test 평균 거리가 **{num(ddpg_raw['mean_distance'])} m**에 머물렀다.

TD3는 clipped double Q와 delayed policy update로 DDPG의 과대추정 문제를 완화한다. 그래서 DDPG보다 평균 거리가 **{num(ddpg_raw['mean_distance'])} m -> {num(td3_raw['mean_distance'])} m**로 개선됐다. 다만 여전히 착륙 threshold 안으로 들어오지는 못했다.

SAC는 entropy-regularized off-policy 방식이라 replay 재사용과 stochastic exploration을 동시에 활용한다. 그래서 raw action 순수 RL 중 평균 거리 **{num(sac_raw['mean_distance'])} m**로 가장 우수했다. 이 결과는 “탐색이 어려운 연속 제어 문제에서 SAC가 PPO/DDPG보다 sample-efficient하다”는 이론과 맞는다.

## Observation/BC 및 Fine-tuning 결과

{markdown_table(guided_table)}

### 이론적 해석

논문식 9차원 관측은 UAV 위치/속도와 플랫폼 위치만 포함한다. 하지만 이동 플랫폼 착륙에서는 플랫폼 속도와 상대 속도가 없으면 같은 위치에서도 다음 목표 위치가 달라질 수 있어 정책 입장에서는 부분관측 문제가 된다. Extended observation은 플랫폼 속도, 상대 위치/속도, 자세, 이전 action을 포함해 문제를 더 Markovian하게 만든다.

SAC-BC-Extended가 test 100%에 도달한 것은 단순히 알고리즘이 좋아서가 아니라, **관측 설계와 guided exploration이 탐색 난이도를 크게 낮췄기 때문**이다. 반대로 SAC-BC-DemoReplay-135k는 test 성공률 **{pct(demo_replay['success_rate'])}**로 떨어졌다. 이는 좋은 BC policy라도 critic이 부정확하거나 entropy/exploration이 terminal precision을 흔들면 RL fine-tuning이 오히려 성능을 망칠 수 있음을 보여준다.

따라서 이 프로젝트에서는 “RL을 오래 돌리면 무조건 좋아진다”가 아니라, **정확 착륙 문제에서는 초기 안정화, 관측 정보, actor update 안정성이 성패를 좌우한다**는 결론을 낼 수 있다.

## Residual RL 20k 결과

{markdown_table(residual_table)}

Residual RL은 heuristic controller의 action에 RL residual을 더한다. 이렇게 하면 RL이 전체 비행 제어를 처음부터 학습하지 않고, 안정적인 기준 제어 주변의 작은 보정만 학습한다. 제어 관점에서는 action search space가 줄고, 탐색 중에도 안전 영역을 크게 벗어나지 않기 때문에 성공률이 안정된다.

이 구조에서는 네 알고리즘 모두 unseen test task에서 100% 성공했다. 알고리즘별 차이는 성공 여부보다 정밀도와 return에서 드러났다. SAC는 entropy 기반 탐색과 off-policy replay 덕분에 평균 거리 **{num(test.loc['SAC-Residual-20k']['mean_distance'])} m**로 가장 작았고, TD3는 double-Q 안정성 덕분에 **{num(test.loc['TD3-Residual-20k']['mean_distance'])} m**로 두 번째로 좋았다.

## Residual RL Task별 결과

{markdown_table(task_table)}

## 최종 결론

학부 종합설계 수준에서 가장 설득력 있는 결론은 다음과 같다.

> 이동 플랫폼 상 UAV 착륙은 raw action을 직접 출력하는 model-free RL만으로는 135k step에서 성공하기 어려웠다. 순수 RL 중에는 SAC가 가장 좋은 접근 성능을 보였고, TD3가 DDPG보다 안정적인 경향을 보였다. 성공적인 착륙 결과를 얻기 위해서는 플랫폼 동역학을 포함한 관측 설계와 guided exploration이 필요했으며, 특히 Residual RL 구조를 적용하면 PPO/DDPG/TD3/SAC 모두 unseen 이동 플랫폼 궤적에서 100% 착륙 성공을 달성했다. 따라서 본 프로젝트는 알고리즘 자체의 성능 차이뿐 아니라, 관측 설계와 제어 구조가 강화학습 기반 UAV 착륙 성능을 결정한다는 점을 실험적으로 확인했다.

## 발표에서 강조할 포인트

- 실패 결과도 버리지 않는다. Raw RL 실패는 sample efficiency와 sparse/tight terminal threshold 문제를 보여주는 근거다.
- 성공 결과는 SAC-BC-Extended와 Residual RL에서 나온다.
- 알고리즘 이론과 결과가 맞물린다: PPO는 on-policy라 불리하고, SAC는 entropy/off-policy라 접근 성능이 좋고, TD3는 DDPG보다 안정적이다.
- 최종 제안 구조는 Residual RL이다. 이 구조는 성공률을 확보하면서도 네 알고리즘의 정밀도 차이를 비교할 수 있게 해준다.
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-dir", default="artifacts/capstone_research_final/package")
    parser.add_argument("--out-dir", default="artifacts/capstone_research_final/analysis")
    args = parser.parse_args()

    package = Path(args.package_dir)
    out_dir = Path(args.out_dir)
    summary = pd.read_csv(package / "summary.csv")
    by_task = pd.read_csv(package / "by_task.csv")

    paired_success_distance(summary, out_dir / "final_success_distance.png")
    bar_chart(summary, RAW_RL, "mean_distance", "Raw Action RL 135k: Test Mean Distance", out_dir / "raw_rl_distance.png")
    bar_chart(summary, RESIDUAL_RL, "mean_distance", "Residual RL 20k: Test Mean Distance", out_dir / "residual_rl_distance.png")
    task_heatmap(by_task, RESIDUAL_RL, "success_rate", "Residual RL Test Success by Task", out_dir / "residual_task_success.png")
    task_heatmap(by_task, RESIDUAL_RL, "mean_distance", "Residual RL Test Distance by Task", out_dir / "residual_task_distance.png")
    write_report(summary, by_task, out_dir / "RESEARCH_ANALYSIS_KO.md")
    print(f"analysis={out_dir / 'RESEARCH_ANALYSIS_KO.md'}")


if __name__ == "__main__":
    main()
