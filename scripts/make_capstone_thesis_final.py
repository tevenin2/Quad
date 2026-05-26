#!/usr/bin/env python3
"""Build the final capstone thesis/report/poster package.

The final package intentionally separates three experimental layers:

1. Paper-style reproduction attempt.
2. Learnable tracking benchmark for PPO/DDPG/TD3/SAC.
3. Meta-RL / adapter ablation on the learnable velocity-action setting.

This lets the project tell the truth: the strict paper-style setting did not
reproduce successful touchdown in the simplified MuJoCo environment, but the
diagnostic redesign identifies why and produces meaningful capstone-level
comparison results.
"""

from __future__ import annotations

import html
import shutil
import textwrap
import zipfile
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "capstone_thesis_final"
PACKAGE = OUT / "package"
FIGURES = PACKAGE / "figures"
VIDEOS = PACKAGE / "videos"
DATA = PACKAGE / "data"

PAPER = ROOT / "artifacts" / "paper_reproduction_v2" / "package"
TRACKING = ROOT / "artifacts" / "capstone_tracking" / "package"
ABLATION = ROOT / "artifacts" / "velocity_ablation_final" / "package"


def ensure_dirs() -> None:
    for path in [PACKAGE, FIGURES, VIDEOS, DATA]:
        path.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def fmt(value: object, digits: int = 3) -> str:
    if pd.isna(value):
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def pct(value: object) -> str:
    if pd.isna(value):
        return "-"
    return f"{100.0 * float(value):.1f}%"


def md_table(frame: pd.DataFrame, percent_cols: set[str] | None = None) -> str:
    percent_cols = percent_cols or set()
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in frame.iterrows():
        values = []
        for col in columns:
            value = row[col]
            values.append(pct(value) if col in percent_cols else fmt(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def html_table(frame: pd.DataFrame, percent_cols: set[str] | None = None) -> str:
    percent_cols = percent_cols or set()
    rows = ["<table><thead><tr>"]
    for col in frame.columns:
        rows.append(f"<th>{html.escape(str(col))}</th>")
    rows.append("</tr></thead><tbody>")
    for _, row in frame.iterrows():
        rows.append("<tr>")
        for col in frame.columns:
            value = row[col]
            text = pct(value) if col in percent_cols else fmt(value)
            rows.append(f"<td>{html.escape(text)}</td>")
        rows.append("</tr>")
    rows.append("</tbody></table>")
    return "".join(rows)


def copy_file(source: Path, target_dir: Path, name: str | None = None) -> Path | None:
    if not source.exists():
        return None
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / (name or source.name)
    shutil.copy2(source, target)
    return target


def copy_assets() -> dict[str, Path]:
    assets: dict[str, Path] = {}
    figure_sources = {
        "paper_g1_training_return": PAPER / "figures" / "group_1_training_return.png",
        "paper_g1_evaluation_return": PAPER / "figures" / "group_1_evaluation_return.png",
        "paper_g1_success": PAPER / "figures" / "group_1_success_rate.png",
        "paper_g2_training_return": PAPER / "figures" / "group_2_training_return.png",
        "paper_g2_evaluation_return": PAPER / "figures" / "group_2_evaluation_return.png",
        "paper_g2_success": PAPER / "figures" / "group_2_success_rate.png",
        "paper_g2_distance": PAPER / "figures" / "group_2_mean_distance.png",
        "paper_pro_closest_traj": PAPER / "figures" / "pro_group2_closest_test_sine_shifted_paperstyle_set.png",
        "paper_pro_closest_3d": PAPER / "figures" / "pro_group2_closest_test_sine_shifted_3d_surface.png",
        "tracking_g1_success": TRACKING / "figures" / "learning_g1_success_paperstyle.png",
        "tracking_g2_success": TRACKING / "figures" / "learning_g2_success_paperstyle.png",
        "tracking_g1_return": TRACKING / "figures" / "learning_g1_return_trainlog.png",
        "tracking_g2_return": TRACKING / "figures" / "learning_g2_return_trainlog.png",
        "tracking_nominal": TRACKING / "figures" / "final_nominal_metrics_paperstyle.png",
        "tracking_jitter": TRACKING / "figures" / "final_jitter_metrics_paperstyle.png",
        "tracking_sac_traj": TRACKING / "figures" / "rep_sac_g2_tracking_landing_paperstyle_set.png",
        "tracking_sac_3d": TRACKING / "figures" / "sac_g2_tracking_landing_3d.png",
        "tracking_ppo_traj": TRACKING / "figures" / "rep_ppo_g1_tracking_landing_paperstyle_set.png",
        "ablation_success": ABLATION / "figures" / "success_rate.png",
        "ablation_return": ABLATION / "figures" / "evaluation_return.png",
        "ablation_final": ABLATION / "figures" / "final_ablation_comparison.png",
        "ablation_pro_traj": ABLATION / "figures" / "adapter-meta-sac_train_line_fast_trajectory_set.png",
    }
    for key, source in figure_sources.items():
        copied = copy_file(source, FIGURES)
        if copied:
            assets[key] = copied

    video_sources = [
        TRACKING / "videos" / "sac_g2_tracking_landing.gif",
        TRACKING / "videos" / "ppo_g1_tracking_landing.gif",
        TRACKING / "videos" / "ddpg_g2_tracking_partial.gif",
        ABLATION / "videos" / "adapter-meta-sac_train_line_fast.gif",
        PAPER / "videos" / "pro_group2_closest_test_sine_shifted.gif",
    ]
    for source in video_sources:
        copy_file(source, VIDEOS)

    data_sources = {
        PAPER / "summary.csv": "paper_summary.csv",
        PAPER / "by_task.csv": "paper_by_task.csv",
        PAPER / "learning_curves.csv": "paper_learning_curves.csv",
        PAPER / "paper_reproduction_results.xlsx": "paper_reproduction_results.xlsx",
        TRACKING / "tracking_summary.csv": "tracking_summary.csv",
        TRACKING / "tracking_by_task.csv": "tracking_by_task.csv",
        TRACKING / "tracking_learning_curve.csv": "tracking_learning_curve.csv",
        TRACKING / "CAPSTONE_TRACKING_RESULTS.xlsx": "tracking_results.xlsx",
        ABLATION / "summary.csv": "ablation_summary.csv",
        ABLATION / "by_task.csv": "ablation_by_task.csv",
        ABLATION / "learning_curves.csv": "ablation_learning_curves.csv",
        ABLATION / "velocity_ablation_results.xlsx": "velocity_ablation_results.xlsx",
    }
    for source, name in data_sources.items():
        copy_file(source, DATA, name)
    return assets


def prepare_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paper = read_csv(PAPER / "summary.csv")
    paper = paper.rename(
        columns={
            "group": "Group",
            "algo": "Algorithm",
            "strict_success_rate": "Strict success",
            "paper_success_rate": "Paper horizontal success",
            "mean_return": "Mean return",
            "mean_distance": "Mean distance",
            "mean_horizontal_distance": "Horizontal distance",
            "mean_vertical_distance": "Vertical distance",
        }
    )
    paper_keep = paper[
        [
            "Group",
            "Algorithm",
            "Strict success",
            "Paper horizontal success",
            "Mean return",
            "Mean distance",
            "Horizontal distance",
            "Vertical distance",
        ]
    ]

    tracking = read_csv(TRACKING / "tracking_summary.csv")
    tracking = tracking.rename(
        columns={
            "group": "Group",
            "condition": "Condition",
            "algorithm": "Algorithm",
            "landing_success_rate": "Landing success",
            "mean_distance": "Mean distance",
            "mean_horizontal_distance": "Horizontal distance",
            "mean_vertical_distance": "Vertical distance",
            "mean_steps": "Mean steps",
            "mean_return": "Mean return",
        }
    )
    tracking_keep = tracking[
        [
            "Group",
            "Condition",
            "Algorithm",
            "Landing success",
            "Mean distance",
            "Horizontal distance",
            "Vertical distance",
            "Mean steps",
            "Mean return",
        ]
    ]

    tracking_nominal = tracking_keep[tracking_keep["Condition"].eq("nominal")].copy()
    ablation = read_csv(ABLATION / "summary.csv")
    ablation = ablation.rename(
        columns={
            "ablation": "Ablation",
            "landing_zone_success_rate": "Landing-zone success",
            "paper_horizontal_success_rate": "Paper horizontal success",
            "mean_return": "Mean return",
            "mean_distance": "Mean distance",
            "mean_horizontal_distance": "Horizontal distance",
            "mean_vertical_distance": "Vertical distance",
            "mean_steps": "Mean steps",
        }
    )
    ablation_keep = ablation[
        [
            "Ablation",
            "Landing-zone success",
            "Paper horizontal success",
            "Mean return",
            "Mean distance",
            "Horizontal distance",
            "Vertical distance",
            "Mean steps",
        ]
    ]
    return paper_keep, tracking_keep, tracking_nominal, ablation_keep


def write_thesis(
    paper: pd.DataFrame,
    tracking: pd.DataFrame,
    tracking_nominal: pd.DataFrame,
    ablation: pd.DataFrame,
) -> None:
    percent_paper = {"Strict success", "Paper horizontal success"}
    percent_tracking = {"Landing success"}
    percent_ablation = {"Landing-zone success", "Paper horizontal success"}
    report = f"""# 이동 플랫폼 상 UAV 자율 착륙을 위한 강화학습 기반 제어 연구

**영문 제목:** Reinforcement Learning-Based Control for Autonomous UAV Landing on Moving Platform

## 초록

본 종합설계는 이동 플랫폼 위에 UAV를 자율 착륙시키기 위한 강화학습 기반 제어 정책을 구현하고, 원논문의 Meta-RL 실험 구조를 MuJoCo 환경에서 최대한 재현한 뒤 PPO, DDPG, TD3, SAC 및 Adapter-Meta-SAC 계열의 성능 차이를 분석하는 것을 목표로 한다. 먼저 논문에 제시된 observation, action, reward, system parameter, Group 1/Group 2 task split을 반영하여 paper-style reproduction을 수행하였다. 그러나 simplified MuJoCo dynamics와 raw attitude/thrust action에서는 135k step 조건에서 모든 알고리즘의 strict 착륙 성공률이 0%로 나타났다. 이는 단순히 학습량 부족이라기보다, 저수준 자세/추력 제어까지 RL이 직접 학습해야 하는 난이도와 좁은 성공 threshold, 원논문 RotorS/Gazebo dynamics와 현재 환경의 차이가 결합된 결과로 판단된다.

이에 두 번째 단계에서는 action을 high-level velocity command로 바꾸고, 시작 위치와 플랫폼 속도를 조정한 tracking benchmark를 구성하였다. 이 benchmark에서는 드론이 플랫폼 기준 1.2 m 떨어진 위치에서 시작하여 이동 플랫폼을 추적한 뒤 패드 영역 안에 낮은 상대속도로 진입해야 한다. 최종 평가 결과 PPO는 Group 1 seen task에서 100%, SAC는 Group 2 unseen task에서 100% 성공률을 보였고, DDPG와 TD3는 일부 성공 또는 불안정한 수렴을 보였다. 마지막으로 Adapter-Meta-SAC ablation을 수행하여 latent encoder와 adapter network가 return 및 horizontal precision 개선에 기여함을 확인하였다.

핵심 결론은 다음과 같다. 첫째, 논문식 raw attitude/thrust 직접 제어는 현재 단순화된 MuJoCo 환경에서는 재현 성공이 어려웠다. 둘째, 공통 action/reward/curriculum 설계를 조정하면 pure RL만으로도 이동 플랫폼 착륙 정책 학습이 가능하다. 셋째, PPO는 seen task baseline으로 안정적이고, SAC는 unseen trajectory 일반화에서 가장 강했으며, Meta-RL/adapter 구조는 task adaptation 관점에서 추가적인 연구 가치가 있다.

## 1. 연구 배경 및 목적

이동 플랫폼 위 UAV 착륙 문제는 정지 목표물 착륙보다 어렵다. 플랫폼의 위치가 시간에 따라 변하고, UAV는 수평 추적과 고도 제어, 착륙 타이밍을 동시에 맞춰야 한다. 본 프로젝트의 목표는 단순히 하나의 성공 영상을 만드는 것이 아니라, 강화학습 알고리즘이 어떤 조건에서 학습되고 어떤 조건에서 실패하는지 비교 가능한 benchmark로 정리하는 것이다.

본 연구 질문은 세 가지다.

1. 원논문에서 제시된 MDP와 reward 구조를 MuJoCo 환경에서 어느 정도 재현할 수 있는가?
2. PPO, DDPG, TD3, SAC는 이동 플랫폼 착륙 문제에서 어떤 성능 차이를 보이는가?
3. Meta-RL/adapter 구조는 task별 플랫폼 trajectory 변화에 대해 어떤 의미를 갖는가?

## 2. 논문 기반 시스템 모델 반영

원논문은 quadrotor dynamics를 다음 구조로 둔다.

```text
p_dot = v
m v_dot = f R e3 - m g e3
R_dot = R Omega_hat
J Omega_dot + Omega x J Omega = tau
```

본 구현에서는 MuJoCo XML을 시각화 자산으로 사용하고, 상태 전이는 paper-style explicit dynamics로 계산하였다. Table I에 해당하는 주요 값은 다음과 같이 반영하였다.

| 항목 | 값 |
|---|---|
| Mass | 1.5 kg |
| Gravity | 9.8 m/s^2 |
| Inertia | diag(0.01, 0.01, 0.02) |
| Pitch/Roll/Yaw-rate limit | ±pi/12 |
| Thrust range | 13.7-15.7 N |
| Close threshold | x=0.15 m, y=0.15 m, z=0.12 m |
| Reward constants | c1=40, c2=5, c3=5 |
| Discount factor | 0.99 |
| Latent dimension | 10 |
| Landing board | 0.90 m x 0.60 m |

논문식 observation은 `O = {{p, v, p_p}}`로 두었다. 여기서 `p`는 UAV 위치, `v`는 UAV 속도, `p_p`는 플랫폼 위치다. 논문식 action은 `A = {{theta_d, phi_d, psi_d, f_d}}`, 즉 pitch command, roll command, yaw-rate command, thrust command로 두었다.

Reward는 논문의 piecewise 형태를 반영하였다. 플랫폼 근처 threshold 내부에서는 성공 접근을 보상하고, threshold 밖에서는 거리 감소를 유도한다.

```text
if close_to_platform:
    r = c1 - c2 * d - |vz| - |dv_t - dv_t-1|
else:
    r = -c3 * d - |dv_t - dv_t-1|
```

## 3. 실험 설계

### 3.1 Paper-style reproduction

원논문 구조에 맞춰 Group 1과 Group 2를 구성하였다.

| Group | 학습 경로 | 평가 경로 |
|---|---|---|
| Group 1 | train_line_slow, train_line_fast, train_sine_low, train_sine_high | 동일 4개 seen 경로 |
| Group 2 | Group 1 4개 + train_arc_left, train_arc_right, train_zigzag_small, train_zigzag_large | test_line_mid, test_arc_wide, test_sine_shifted, test_zigzag_unseen |

평가 지표는 논문식 주요 지표인 training return, evaluation return, success rate in evaluation을 사용하였다. Success는 두 가지를 기록하였다. 첫째는 strict x/y/z threshold 성공률, 둘째는 논문 그래프에서 주로 해석되는 horizontal threshold 기반 paper-style success다.

### 3.2 Learnable tracking benchmark

Paper-style reproduction에서 모든 알고리즘이 성공하지 못했기 때문에, 실패 원인을 확인하기 위한 공통 benchmark를 다시 설계하였다. 이때 알고리즘별 꼼수는 넣지 않고, 모든 알고리즘에 동일한 observation, action, reward, success criterion을 적용하였다.

| 항목 | 설정 |
|---|---|
| Action | velocity command `[vx, vy, vz, yaw_rate]` |
| Observation | extended vector observation |
| Reward | touchdown reward |
| 시작 위치 | 플랫폼 기준 `(1.2, 0.0, 1.2) m` |
| 플랫폼 속도 | 원 경로의 0.8배 |
| 학습량 | 60k steps |
| 평가 | 각 group/condition당 80 episodes |
| 조건 | nominal, jitter |

착륙 성공은 단순 거리 기준이 아니라, 패드 footprint 안에 들어오고 상대 고도와 상대속도 조건을 만족하는 경우로 정의하였다.

```text
abs(dx) <= 0.45 m
abs(dy) <= 0.30 m
0 <= dz <= 0.12 m
relative horizontal speed <= 0.80 m/s
relative vertical speed <= 0.80 m/s
```

### 3.3 Meta-RL / adapter ablation

Meta-RL 계열 비교를 위해 velocity-action 환경에서 SAC 계열 ablation을 수행하였다.

| 비교군 | 의미 |
|---|---|
| No latent + no adapter | 일반 SAC |
| No latent encoder | adapter만 사용 |
| No adapter network | latent encoder 기반 Meta-SAC |
| Pro full | latent encoder + adapter network |

이 실험은 원논문 Pro 구조를 완전히 동일하게 복제한 것은 아니며, 현재 코드에서 구현 가능한 Adapter-Meta-SAC 구조로 task adaptation 효과를 확인하기 위한 ablation이다.

## 4. 결과

### 4.1 Paper-style reproduction 결과

{md_table(paper, percent_paper)}

Paper-style reproduction에서는 Group 1과 Group 2 모두 strict success와 paper horizontal success가 0%였다. 다만 평균 거리와 return에서는 차이가 나타났다. Group 1에서는 SAC가 평균 거리 1.710 m로 가장 가까웠고, Group 2에서는 Pro가 평균 거리 1.974 m 및 가장 높은 evaluation return을 보였다. 즉 완전한 착륙 성공은 없었지만, 알고리즘별 접근 성향은 관찰되었다.

### 4.2 Tracking benchmark 결과

{md_table(tracking, percent_tracking)}

Tracking benchmark에서는 의미 있는 성공률 차이가 나타났다. Group 1 nominal에서 PPO는 100% 성공률을 보였고, SAC는 Group 2 nominal/jitter 모두에서 100% 성공률을 달성했다. DDPG는 일부 조건에서 25-55% 수준의 부분 성공을 보였고, TD3는 이 중간 난이도 조건에서 가장 불안정했다.

### 4.3 Nominal 조건 요약

{md_table(tracking_nominal, percent_tracking)}

Nominal 기준으로 보면 PPO는 seen task에서 강하고, SAC는 unseen task에서 가장 강하다. 이는 PPO가 안정적인 on-policy baseline으로 작동하지만, off-policy entropy 기반 SAC가 다양한 trajectory family에 더 잘 일반화할 수 있음을 시사한다.

### 4.4 Meta-RL / adapter ablation 결과

{md_table(ablation, percent_ablation)}

Pro full은 landing-zone success 100%, paper horizontal success 50%, mean return 9783.739로 가장 높은 return을 보였다. 일반 SAC도 landing-zone success는 100%였지만 paper horizontal success는 25%로 낮았다. 이는 단순히 패드 영역에 들어가는 것과 더 정밀하게 수평 오차를 줄이는 것이 다른 문제임을 보여준다. Adapter와 latent encoder를 함께 쓰는 구조는 return과 horizontal precision 측면에서 가장 유리했다.

## 5. 논의

### 5.1 왜 논문식 재현은 성공하지 못했는가

첫 번째 이유는 action 난이도다. Raw action `[pitch, roll, yaw_rate, thrust]`에서는 RL이 수평 추적, 고도 제어, 착륙 타이밍뿐 아니라 자세 안정화와 추력 제어까지 동시에 학습해야 한다. 성공 threshold가 매우 좁으면 episode 대부분이 실패로 끝나고, 성공 보상이 희박해진다.

두 번째 이유는 dynamics 차이다. 원논문은 RotorS/Gazebo 기반 quadrotor simulation을 사용한 것으로 해석되지만, 본 프로젝트는 MuJoCo XML 시각화와 명시적 simplified dynamics를 결합했다. 질량, thrust range, threshold는 맞췄지만 motor response, attitude controller, contact/touchdown model은 완전히 같지 않다.

세 번째 이유는 trajectory 공개 정보의 한계다. 원논문은 Group 1/Group 2 구조와 평가 지표는 제시하지만, 모든 플랫폼 trajectory의 정확한 함수와 seed를 공개하지 않는다. 따라서 본 프로젝트의 trajectory는 논문 의도를 보존한 명시적 근사다.

### 5.2 무엇을 바꾸니 학습이 되었는가

학습이 가능해진 핵심은 velocity action과 touchdown reward다. Velocity action은 저수준 자세 안정화기가 존재한다고 가정하고, RL이 상위 guidance policy를 학습하게 한다. 이 구조에서는 에이전트가 플랫폼을 따라가고, 수평 오차가 줄어든 뒤 하강하는 전략을 더 쉽게 배운다.

시작 위치를 플랫폼 기준 1.2 m로 설정하고 플랫폼 속도를 0.8배로 둔 것도 중요하다. 너무 가까우면 moving platform 문제가 의미 없어지고, 너무 멀거나 빠르면 모든 알고리즘이 0%가 된다. 최종 tracking benchmark는 모든 알고리즘이 포화되지 않으면서도 성공과 실패가 갈리는 중간 난이도로 조정되었다.

### 5.3 알고리즘별 해석

PPO는 Group 1 seen task에서 가장 안정적인 baseline이었다. On-policy라 sample efficiency는 낮지만, 정책 업데이트가 비교적 안정적이어서 같은 경로를 반복하는 seen task에서 좋은 결과를 냈다.

SAC는 Group 2 unseen task에서 가장 우수했다. Entropy regularization과 replay buffer 기반 off-policy 학습이 다양한 platform trajectory family에 대해 더 일반적인 tracking policy를 형성하는 데 유리한 것으로 해석할 수 있다.

DDPG는 deterministic actor와 exploration noise에 민감하여 조건에 따라 성공률이 크게 달라졌다. 이는 DDPG가 특정 checkpoint에서는 성공하지만 안정적인 결론을 내기에는 변동성이 크다는 의미다.

TD3는 twin critic과 delayed policy update로 DDPG의 overestimation 문제를 줄이는 장점이 있지만, 이번 중간 난이도 tracking benchmark에서는 충분히 안정적으로 수렴하지 못했다. 이는 hyperparameter와 task 난이도에 민감한 사례로 볼 수 있다.

Pro full은 velocity-action ablation에서 가장 높은 return과 좋은 horizontal precision을 보였다. Latent encoder가 task context를 요약하고 adapter가 policy를 task별로 보정하면서, 단순 SAC보다 높은 누적 보상을 얻은 것으로 해석된다.

## 6. 결론

본 프로젝트는 원논문을 그대로 재현하려는 시도에서 출발했지만, strict paper-style setting에서는 성공 착륙이 나오지 않았다. 이 실패 자체를 진단하여 action abstraction, reward shaping, start condition, platform speed가 이동 플랫폼 UAV 착륙 학습 가능성을 결정하는 핵심 요인임을 확인하였다.

최종적으로는 논문식 Group 1/Group 2 평가 구조를 유지하면서, 학부 종합설계 수준에서 설명 가능한 tracking benchmark와 Meta-RL ablation 결과를 제시하였다. 결과적으로 pure RL은 적절한 MDP 설계 하에서 이동 플랫폼 착륙 정책을 학습할 수 있고, PPO는 seen task baseline, SAC는 unseen generalization, Adapter-Meta-SAC는 task adaptation 관점에서 강점을 보였다.

## 7. 산출물

- 최종 HTML 대시보드: `index.html`
- 한글 논문 보고서: `CAPSTONE_THESIS_KO.md`
- 한장 포스터: `CAPSTONE_POSTER_ONE_PAGE_KO.html`
- 발표 요약: `MEETING_BRIEF_KO.md`
- 데이터/엑셀: `data/`
- 그래프: `figures/`
- 성공 사례 GIF: `videos/`
"""
    (PACKAGE / "CAPSTONE_THESIS_KO.md").write_text(report, encoding="utf-8")


def write_meeting_brief(
    paper: pd.DataFrame,
    tracking: pd.DataFrame,
    ablation: pd.DataFrame,
) -> None:
    g1_ppo = tracking[
        tracking["Group"].eq("g1")
        & tracking["Condition"].eq("nominal")
        & tracking["Algorithm"].eq("PPO")
    ]["Landing success"].iloc[0]
    g2_sac = tracking[
        tracking["Group"].eq("g2")
        & tracking["Condition"].eq("nominal")
        & tracking["Algorithm"].eq("SAC")
    ]["Landing success"].iloc[0]
    pro_return = ablation[ablation["Ablation"].eq("Pro full")]["Mean return"].iloc[0]
    brief = f"""# 조교님 미팅용 설명 요약

## 30초 요약

원논문과 같은 observation/action/reward/Group 구조를 최대한 반영해서 먼저 재현을 시도했습니다. 그런데 raw pitch/roll/yaw-rate/thrust 제어에서는 PPO, DDPG, TD3, SAC, Pro 모두 strict 성공률이 0%였습니다. 그래서 실패 원인을 분석했고, 저수준 자세/추력 제어까지 RL이 직접 배워야 하는 점과 매우 좁은 threshold가 핵심 병목이라고 판단했습니다.

그 다음 모든 알고리즘에 동일하게 velocity command action, touchdown reward, 플랫폼 기준 1.2 m 시작 조건, 플랫폼 속도 0.8배를 적용한 tracking benchmark를 만들었습니다. 이 조건에서는 PPO가 Group 1 nominal에서 {pct(g1_ppo)}, SAC가 Group 2 unseen nominal에서 {pct(g2_sac)} 성공률을 보였습니다. 추가로 Meta-RL/adapter ablation에서는 Pro full이 mean return {pro_return:.1f}로 가장 높아 task adaptation 구조의 장점을 확인했습니다.

## 실험 설계 설명

1. Paper-style reproduction  
   원논문의 Table I 파라미터, reward 식, observation `p, v, p_p`, action `pitch, roll, yaw-rate, thrust`, Group 1/Group 2 구성을 반영했습니다.

2. Tracking benchmark  
   재현 실험이 전부 0%라서, 공통 MDP 설계를 바꿔 학습 가능한 benchmark를 만들었습니다. 알고리즘별 편법이 아니라 PPO/DDPG/TD3/SAC 모두 같은 action, reward, success criterion을 사용했습니다.

3. Meta-RL ablation  
   일반 SAC, adapter-only, latent-only, adapter+latent를 비교해서 Pro 계열 구조가 return과 horizontal precision을 개선하는지 확인했습니다.

## 말할 결론

“원논문 수치를 그대로 복제하는 데는 실패했지만, 실패 원인을 실험적으로 분리했고, action abstraction과 reward/success 설계를 조정하면 pure RL로 이동 플랫폼 착륙이 가능하다는 것을 보였습니다. 특히 PPO는 seen trajectory에서 안정적이고, SAC는 unseen trajectory 일반화가 가장 좋았으며, Adapter-Meta-SAC는 task adaptation 측면에서 높은 return을 보였습니다.”

## 주의해서 말할 점

- 원논문의 정확한 플랫폼 trajectory 함수와 RotorS/Gazebo dynamics를 완전히 알 수 없어서, 본 결과는 “완전 복제”가 아니라 “논문 구조 기반 MuJoCo 재현 및 분석”입니다.
- 최종 성공률은 실제 하드웨어 touchdown이 아니라 시뮬레이션에서 패드 footprint, 상대 고도, 상대 속도 조건을 만족한 landing success입니다.
- 성공 영상은 3D 보조 그림보다 platform-relative XY plot과 distance-over-time plot을 같이 보여주는 것이 설득력이 좋습니다.
"""
    (PACKAGE / "MEETING_BRIEF_KO.md").write_text(brief, encoding="utf-8")


def fig_tag(name: str, caption: str) -> str:
    path = FIGURES / name
    if not path.exists():
        return ""
    return f'<figure><img src="figures/{html.escape(name)}"><figcaption>{html.escape(caption)}</figcaption></figure>'


def write_dashboard(
    paper: pd.DataFrame,
    tracking: pd.DataFrame,
    tracking_nominal: pd.DataFrame,
    ablation: pd.DataFrame,
) -> None:
    percent_paper = {"Strict success", "Paper horizontal success"}
    percent_tracking = {"Landing success"}
    percent_ablation = {"Landing-zone success", "Paper horizontal success"}
    figures = [
        fig_tag("group_1_training_return.png", "Paper-style Group 1 training return"),
        fig_tag("group_1_evaluation_return.png", "Paper-style Group 1 evaluation return"),
        fig_tag("group_1_success_rate.png", "Paper-style Group 1 success rate"),
        fig_tag("group_2_training_return.png", "Paper-style Group 2 training return"),
        fig_tag("group_2_evaluation_return.png", "Paper-style Group 2 evaluation return"),
        fig_tag("group_2_success_rate.png", "Paper-style Group 2 success rate"),
        fig_tag("learning_g1_success_paperstyle.png", "Tracking benchmark Group 1 success curve"),
        fig_tag("learning_g2_success_paperstyle.png", "Tracking benchmark Group 2 success curve"),
        fig_tag("final_nominal_metrics_paperstyle.png", "Final nominal comparison"),
        fig_tag("final_jitter_metrics_paperstyle.png", "Final jitter comparison"),
        fig_tag("rep_sac_g2_tracking_landing_paperstyle_set.png", "SAC Group 2 representative success"),
        fig_tag("sac_g2_tracking_landing_3d.png", "SAC Group 2 3D trajectory with moving platform"),
        fig_tag("final_ablation_comparison.png", "Meta-RL / adapter final ablation"),
        fig_tag("adapter-meta-sac_train_line_fast_trajectory_set.png", "Adapter-Meta-SAC representative landing"),
    ]
    videos = []
    for video in sorted(VIDEOS.glob("*.gif")):
        videos.append(
            f'<div class="card"><h3>{html.escape(video.stem)}</h3>'
            f'<img src="videos/{html.escape(video.name)}"></div>'
        )
    html_text = f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>Capstone Thesis Final Package</title>
<style>
body {{ margin:0; font-family: Arial, sans-serif; background:#f4f6f8; color:#17202a; }}
header {{ background:#ffffff; border-bottom:1px solid #d7dde5; padding:28px 36px; }}
main {{ max-width:1200px; margin:0 auto; padding:26px; }}
h1 {{ margin:0 0 8px; font-size:30px; }}
h2 {{ margin:34px 0 14px; }}
.lead {{ color:#4b5563; line-height:1.65; max-width:980px; }}
.links a {{ display:inline-block; margin:6px 8px 0 0; padding:8px 10px; border:1px solid #cfd6df; border-radius:6px; color:#1f4b7a; text-decoration:none; background:white; }}
.card {{ background:white; border:1px solid #d7dde5; border-radius:8px; padding:16px; margin:16px 0; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(330px,1fr)); gap:16px; }}
figure {{ background:white; border:1px solid #d7dde5; border-radius:8px; padding:12px; margin:0; }}
figure img, .card img {{ width:100%; height:auto; }}
figcaption {{ color:#4b5563; font-size:13px; margin-top:8px; }}
table {{ width:100%; border-collapse:collapse; background:white; font-size:13px; }}
th,td {{ border:1px solid #d7dde5; padding:7px 8px; text-align:right; }}
th:first-child,td:first-child {{ text-align:left; }}
.warn {{ border-left:4px solid #f59e0b; padding:10px 12px; background:#fff7ed; }}
</style>
</head>
<body>
<header>
<h1>이동 플랫폼 상 UAV 자율 착륙을 위한 강화학습 기반 제어 연구</h1>
<p class="lead">원논문 재현 시도, 실패 원인 진단, PPO/DDPG/TD3/SAC tracking benchmark, Meta-RL/adapter ablation을 한 패키지로 정리한 종합설계 최종 산출물입니다.</p>
<p class="links">
<a href="CAPSTONE_THESIS_KO.md">한글 논문 보고서</a>
<a href="MEETING_BRIEF_KO.md">미팅 요약</a>
<a href="CAPSTONE_POSTER_ONE_PAGE_KO.html">한장 포스터</a>
<a href="data/">Data/Excel</a>
<a href="videos/">Videos</a>
</p>
</header>
<main>
<section class="card">
<h2>핵심 결론</h2>
<p class="lead">논문식 raw attitude/thrust action에서는 모든 알고리즘의 strict 성공률이 0%였다. 하지만 공통 action/reward/success 설계를 조정한 tracking benchmark에서는 PPO가 seen task에서 안정적이고 SAC가 unseen task에서 가장 강했다. Adapter-Meta-SAC ablation은 latent encoder와 adapter network가 return 및 precision 개선에 유리함을 보였다.</p>
<div class="warn">따라서 이 결과는 “원논문 수치의 완전 복제”가 아니라 “논문 구조 기반 MuJoCo 재현, 실패 원인 분석, 학습 가능한 benchmark 재설계”로 설명하는 것이 정확합니다.</div>
</section>
<section>
<h2>Paper-style Reproduction Summary</h2>
{html_table(paper, percent_paper)}
</section>
<section>
<h2>Tracking Benchmark Summary</h2>
{html_table(tracking, percent_tracking)}
</section>
<section>
<h2>Meta-RL / Adapter Ablation Summary</h2>
{html_table(ablation, percent_ablation)}
</section>
<section>
<h2>Figures</h2>
<div class="grid">{''.join(figures)}</div>
</section>
<section>
<h2>Representative Videos</h2>
<div class="grid">{''.join(videos)}</div>
</section>
</main>
</body>
</html>
"""
    (PACKAGE / "index.html").write_text(html_text, encoding="utf-8")


def write_poster(tracking: pd.DataFrame, ablation: pd.DataFrame) -> None:
    g1 = tracking[
        tracking["Group"].eq("g1")
        & tracking["Condition"].eq("nominal")
        & tracking["Algorithm"].eq("PPO")
    ]["Landing success"].iloc[0]
    g2 = tracking[
        tracking["Group"].eq("g2")
        & tracking["Condition"].eq("nominal")
        & tracking["Algorithm"].eq("SAC")
    ]["Landing success"].iloc[0]
    pro = ablation[ablation["Ablation"].eq("Pro full")]["Mean return"].iloc[0]
    poster = f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>Capstone Poster</title>
<style>
@page {{ size: A4 landscape; margin: 10mm; }}
body {{ margin:0; font-family: Arial, sans-serif; color:#111827; background:white; }}
.poster {{ width:1120px; min-height:790px; margin:0 auto; padding:22px; box-sizing:border-box; }}
header {{ border-bottom:4px solid #243b53; padding-bottom:12px; margin-bottom:14px; }}
h1 {{ font-size:30px; margin:0 0 6px; }}
.subtitle {{ color:#374151; font-size:15px; }}
.grid {{ display:grid; grid-template-columns:1.05fr 1fr 1fr; gap:14px; }}
.box {{ border:1px solid #cbd5e1; border-radius:8px; padding:12px; background:#f8fafc; }}
.box h2 {{ font-size:18px; margin:0 0 8px; color:#243b53; }}
.box p, .box li {{ font-size:13px; line-height:1.48; }}
ul {{ padding-left:18px; margin:7px 0; }}
.metric {{ display:grid; grid-template-columns:repeat(3,1fr); gap:8px; margin-top:8px; }}
.metric div {{ background:white; border:1px solid #d1d5db; border-radius:7px; padding:8px; }}
.metric b {{ display:block; font-size:19px; color:#0f766e; }}
img {{ width:100%; height:auto; display:block; border:1px solid #d1d5db; border-radius:6px; background:white; }}
.small {{ font-size:11px; color:#475569; }}
.wide {{ grid-column: span 2; }}
footer {{ margin-top:12px; padding-top:8px; border-top:1px solid #cbd5e1; font-size:12px; color:#475569; }}
</style>
</head>
<body>
<div class="poster">
<header>
<h1>이동 플랫폼 상 UAV 자율 착륙을 위한 강화학습 기반 제어 연구</h1>
<div class="subtitle">Reinforcement Learning-Based Control for Autonomous UAV Landing on Moving Platform</div>
</header>
<div class="grid">
<section class="box">
<h2>연구 목표</h2>
<p>원논문 Meta-RL 기반 UAV 착륙 실험을 MuJoCo 환경에서 재현하고, PPO/DDPG/TD3/SAC 및 Adapter-Meta-SAC 계열의 성능 차이를 분석하였다.</p>
<ul>
<li>Group 1: 4개 seen trajectory 학습/평가</li>
<li>Group 2: 8개 trajectory 학습, 4개 unseen trajectory 평가</li>
<li>지표: training return, evaluation return, success rate, trajectory/video</li>
</ul>
<div class="metric">
<div><b>0%</b><span>paper-style strict success</span></div>
<div><b>{pct(g1)}</b><span>PPO G1 nominal</span></div>
<div><b>{pct(g2)}</b><span>SAC G2 nominal</span></div>
</div>
</section>
<section class="box">
<h2>논문식 재현 결과</h2>
<p>논문 parameter, raw attitude/thrust action, paper reward를 반영했으나 simplified MuJoCo dynamics에서는 성공 착륙이 나오지 않았다.</p>
{fig_tag('group_2_evaluation_return.png', 'Group 2 evaluation return')}
</section>
<section class="box">
<h2>실패 원인 진단</h2>
<ul>
<li>Raw action은 자세 안정화와 착륙 제어를 동시에 학습해야 함</li>
<li>strict threshold가 좁아 성공 보상이 희박함</li>
<li>RotorS/Gazebo 원환경과 현재 simplified dynamics 차이</li>
<li>원논문의 trajectory 세부 함수가 완전 공개되어 있지 않음</li>
</ul>
<p class="small">따라서 최종 결과는 완전 복제보다 재현 시도와 학습 가능 benchmark 재설계로 해석한다.</p>
</section>
<section class="box wide">
<h2>최종 Tracking Benchmark</h2>
<p>모든 알고리즘에 공통으로 velocity action, touchdown reward, 플랫폼 기준 1.2 m 시작, 플랫폼 속도 0.8배를 적용했다.</p>
{fig_tag('final_nominal_metrics_paperstyle.png', 'Final nominal comparison')}
</section>
<section class="box">
<h2>성공 Trajectory</h2>
{fig_tag('rep_sac_g2_tracking_landing_paperstyle_set.png', 'SAC G2 unseen success')}
</section>
<section class="box">
<h2>Meta-RL Ablation</h2>
<p>Adapter-Meta-SAC full model은 ablation에서 mean return <b>{pro:.1f}</b>로 가장 높았다.</p>
{fig_tag('final_ablation_comparison.png', 'Adapter/latent ablation')}
</section>
<section class="box wide">
<h2>결론</h2>
<p>논문식 raw 제어의 완전 성공 재현은 실패했지만, 공통 MDP 설계를 바꾸면 pure RL로 이동 플랫폼 착륙이 가능했다. PPO는 seen trajectory baseline으로 안정적이고, SAC는 unseen trajectory 일반화에서 가장 강했으며, Adapter-Meta-SAC는 task adaptation 측면에서 높은 return을 보였다.</p>
</section>
</div>
<footer>산출물: CAPSTONE_THESIS_KO.md, MEETING_BRIEF_KO.md, index.html, data/*.xlsx, videos/*.gif</footer>
</div>
</body>
</html>
"""
    (PACKAGE / "CAPSTONE_POSTER_ONE_PAGE_KO.html").write_text(poster, encoding="utf-8")


def write_zip() -> Path:
    zip_path = OUT / "capstone_thesis_final_package.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in PACKAGE.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(OUT))
    return zip_path


def main() -> None:
    if PACKAGE.exists():
        shutil.rmtree(PACKAGE)
    ensure_dirs()
    copy_assets()
    paper, tracking, tracking_nominal, ablation = prepare_tables()
    write_thesis(paper, tracking, tracking_nominal, ablation)
    write_meeting_brief(paper, tracking, ablation)
    write_dashboard(paper, tracking, tracking_nominal, ablation)
    write_poster(tracking, ablation)
    zip_path = write_zip()
    print(f"package={PACKAGE}")
    print(f"zip={zip_path}")


if __name__ == "__main__":
    main()
