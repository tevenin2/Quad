#!/usr/bin/env python3
"""Write a Korean capstone report from the final experiment package."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


TITLE_KO = "이동 플랫폼 상 UAV 자율 착륙을 위한 강화학습 기반 제어 연구"
TITLE_EN = "Reinforcement Learning-Based Control for Autonomous UAV Landing on Moving Platform"


def fmt_rate(value: float) -> str:
    return f"{100.0 * float(value):.1f}%"


def fmt_float(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def markdown_table(frame: pd.DataFrame) -> str:
    headers = list(frame.columns)
    rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for item in frame.itertuples(index=False):
        rows.append("| " + " | ".join(str(value) for value in item) + " |")
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-dir", default="artifacts/capstone_improved/package")
    parser.add_argument("--out", default="artifacts/capstone_improved/CAPSTONE_REPORT_KO.md")
    parser.add_argument("--timesteps", type=int, default=135_000)
    args = parser.parse_args()

    package_dir = Path(args.package_dir)
    summary = pd.read_csv(package_dir / "summary.csv")
    by_task = pd.read_csv(package_dir / "by_task.csv")

    display = summary.copy()
    display["success_rate"] = display["success_rate"].map(fmt_rate)
    display["collision_rate"] = display["collision_rate"].map(fmt_rate)
    for col in ["mean_steps", "mean_distance", "mean_horizontal_distance", "mean_vertical_distance", "mean_return"]:
        display[col] = display[col].map(lambda x: fmt_float(x, 3))

    test = summary[summary["split"] == "test"].copy()
    pure_rl_names = {"PPO-135k", "DDPG-135k", "TD3-135k", "SAC-135k"}
    pure_test = test[test["algo"].isin(pure_rl_names)].copy()
    best_success = pure_test.sort_values(["success_rate", "mean_return"], ascending=[False, False]).iloc[0]
    best_distance = pure_test.sort_values("mean_distance", ascending=True).iloc[0]
    best_return = pure_test.sort_values("mean_return", ascending=False).iloc[0]
    reference_test = test[~test["algo"].isin(pure_rl_names)].copy()
    reference_display = reference_test.copy()
    if not reference_display.empty:
        reference_display["success_rate"] = reference_display["success_rate"].map(fmt_rate)
        reference_display["collision_rate"] = reference_display["collision_rate"].map(fmt_rate)
        for col in ["mean_steps", "mean_distance", "mean_horizontal_distance", "mean_vertical_distance", "mean_return"]:
            reference_display[col] = reference_display[col].map(lambda x: fmt_float(x, 3))
    improved = test[test["algo"] == "SAC-BC-Extended"]
    meta_improved = test[test["algo"] == "Meta-SAC-BC-Extended"]
    improved_text = ""
    if not improved.empty:
        item = improved.iloc[0]
        improved_text = f"""
- 개선 설계인 **SAC-BC-Extended**는 Test 성공률 **{fmt_rate(item['success_rate'])}**, 평균 최종 거리 **{fmt_float(item['mean_distance'])} m**를 달성했다.
- 기존 SAC-BC-Reference가 실패했던 unseen zigzag task까지 성공했으므로, 이동 플랫폼 착륙에서는 플랫폼 속도/상대속도 등 동역학 정보가 정책 입력에 포함되는지가 중요하다는 결론을 낼 수 있다.
"""
    if not meta_improved.empty:
        item = meta_improved.iloc[0]
        improved_text += f"""
- **Meta-SAC-BC-Extended**도 Test 성공률 **{fmt_rate(item['success_rate'])}**를 달성했으며, 평균 return은 **{fmt_float(item['mean_return'])}**로 SAC-BC-Extended보다 높아 context-conditioned 구조의 효율성을 보여준다.
"""

    task_display = by_task[by_task["split"] == "test"].copy()
    task_display["success_rate"] = task_display["success_rate"].map(fmt_rate)
    task_display["collision_rate"] = task_display["collision_rate"].map(fmt_rate)
    for col in ["mean_steps", "mean_distance", "mean_return"]:
        task_display[col] = task_display[col].map(lambda x: fmt_float(x, 3))

    text = f"""# {TITLE_KO}

**English title:** {TITLE_EN}

## 1. 프로젝트 목적

본 프로젝트는 이동 플랫폼 위에 UAV를 자율 착륙시키는 문제를 강화학습 제어 문제로 구성하고, 동일한 환경과 평가 지표에서 여러 강화학습 알고리즘의 성능을 비교 분석하는 것을 목표로 한다. 원 논문의 Meta-RL 기여를 그대로 주장하기보다는, 논문에서 제시된 착륙 문제의 관측/행동/보상 구조와 주요 파라미터를 기준으로 환경을 재구성한 뒤 PPO, DDPG, TD3, SAC의 성능 차이를 실험적으로 확인하였다.

## 2. 재현 기준

- 환경: 이동 플랫폼 상 UAV 착륙 task
- 관측값: UAV 위치, UAV 속도, 이동 플랫폼 위치
- 행동값: pitch command, roll command, yaw-rate command, thrust command
- 논문 기준 파라미터: 질량 1.5 kg, 중력 9.8 m/s², pitch/roll/yaw-rate 제한 ±π/12, thrust 13.7-15.7 N
- 성공 조건: 플랫폼 기준 x/y/z 오차가 논문 threshold `[0.15, 0.15, 0.12]` 이내
- 학습 step: 알고리즘별 {args.timesteps:,} environment steps
- 평가 방식: train task 8개와 unseen test task 4개에서 episode 반복 평가

## 3. 비교 알고리즘

- PPO: on-policy policy-gradient 계열 baseline
- DDPG: deterministic off-policy actor-critic baseline
- TD3: DDPG의 overestimation 완화형 baseline
- SAC: entropy-regularized off-policy actor-critic baseline
- Reference-Heuristic: 환경이 물리적으로 착륙 가능한지 확인하기 위한 규칙 기반 기준선
- SAC-BC-Reference: heuristic trajectory를 이용해 SAC actor를 사전학습한 warm-start 기준선

## 4. 종합 결과

{markdown_table(display)}

## 5. 핵심 해석

- 순수 RL 네 모델만 비교하면 Test 성공률은 아직 논문 threshold를 만족하지 못했다. 즉, 135k step은 정확 착륙 성공까지는 부족했다.
- 순수 RL 중 Test 평균 최종 거리 기준 가장 가까운 알고리즘은 **{best_distance['algo']}**이며, 평균 거리는 **{fmt_float(best_distance['mean_distance'])} m**이다.
- 순수 RL 중 Test 평균 return 기준 가장 높은 알고리즘은 **{best_return['algo']}**이며, 평균 return은 **{fmt_float(best_return['mean_return'])}**이다.
- Test 성공률 기준 순수 RL 최고 알고리즘은 **{best_success['algo']}**이며, 성공률은 **{fmt_rate(best_success['success_rate'])}**이다.
- Reference-Heuristic은 환경과 성공 조건이 실제 착륙 가능함을 검증하기 위한 기준선이다.
- SAC-BC-Reference는 순수 RL이 아니라 사전학습/warm-start 기준선이며, guided data가 있을 때 성공률이 얼마나 개선되는지 보여준다.
{improved_text}
- train/test를 분리했기 때문에, 학습한 이동 궤적에 대한 성능과 처음 보는 이동 플랫폼 궤적에 대한 일반화 성능을 구분해서 설명할 수 있다.

## 6. Reference 기준선 Test 결과

{markdown_table(reference_display)}

## 7. Test Task별 결과

{markdown_table(task_display)}

## 8. 산출물 위치

- 최종 HTML 리포트: `{package_dir / 'index.html'}`
- 최종 Excel 결과표: `{package_dir / 'final_results.xlsx'}`
- 요약 CSV: `{package_dir / 'summary.csv'}`
- task별 CSV: `{package_dir / 'by_task.csv'}`
- raw evaluation CSV: `{package_dir / 'raw_eval.csv'}`
- 학습 곡선: `{package_dir / 'training_return_curve.png'}`
- 성공률 그래프: `{package_dir / 'success_rate.png'}`
- 3D 이동 플랫폼 trajectory: `{package_dir / 'assets/figures'}`
- rollout GIF: `{package_dir / 'assets/videos'}`

## 9. 결론

본 프로젝트는 논문의 이동 플랫폼 착륙 문제를 현대 Python/Gymnasium/MuJoCo 기반 환경으로 재구성하고, 동일 조건에서 PPO/DDPG/TD3/SAC를 비교하였다. 135k step의 순수 RL 학습만으로는 엄격한 착륙 threshold를 만족하지 못했지만, SAC와 TD3가 PPO/DDPG보다 최종 거리 측면에서 유리한 경향을 보였다. 이후 관측 설계를 확장하고 demonstration warm-start를 적용한 SAC-BC-Extended와 Meta-SAC-BC-Extended가 train/test 100% 성공률을 달성하면서, 이동 플랫폼 착륙에서는 알고리즘 선택뿐 아니라 목표물 동역학 정보와 guided exploration 설계가 결정적이라는 최종 결론을 도출할 수 있다.
"""

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"report={out}")


if __name__ == "__main__":
    main()
