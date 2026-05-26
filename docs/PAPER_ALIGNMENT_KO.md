# 논문 기준 파라미터 정렬 현황

이 문서는 논문 *Autonomous Landing of the Quadrotor on the Mobile Platform via Meta Reinforcement Learning*의 Table I 및 시뮬레이션 설정을 현재 코드에 어떻게 반영했는지 정리한다.

## 반영한 논문 파라미터

기준 상수는 `src/meta_landing/paper_config.py`에 모았다.

| 항목 | 논문 값 | 코드 |
|---|---:|---|
| 드론 질량 `m` | `1.5 kg` | `PAPER_PARAMS.mass` |
| 중력 `g` | `9.8 m/s^2` | `PAPER_PARAMS.gravity` |
| 관성 `J` | `diag[0.01, 0.01, 0.02] kg*m^2` | `PAPER_PARAMS.inertia` |
| pitch limit `theta_d` | `[-pi/12, pi/12]` | normalized action을 해당 범위로 scaling |
| roll limit `phi_d` | `[-pi/12, pi/12]` | normalized action을 해당 범위로 scaling |
| yaw-rate/action limit | `[-pi/12, pi/12]` | normalized action을 해당 범위로 scaling |
| thrust `f_d` | `[13.7, 15.7]` | normalized action을 Newton 단위 thrust로 scaling |
| threshold `th0` | `[0.15, 0.15, 0.12]^T` | reward close 조건 및 success 조건 |
| reward constants | `c1,c2,c3 = 40,5,5` | `PaperLandingEnv._reward()` |
| learning rates `alpha_i` | `0.0002` | SAC/Meta-SAC 기본 lr |
| discount/beta 표기값 | `0.99` | `gamma=0.99` |
| latent dimension | `10` | `MetaSACConfig.latent_dim` |
| training frequency | `50 Hz` | `frame_dt=0.02` |
| evaluation frequency | `100 Hz` | trajectory figure sampling 기본값 |
| simulation space | `10 m x 10 m x 8 m` | workspace bound |
| landing board | `90 cm x 60 cm x 11 mm` | success/collision 기준과 manifest에 기록 |

## 구현상 남아 있는 차이

- 논문은 RotorS/Gazebo 기반이고, 현재 `PaperLandingEnv`는 MuJoCo mesh를 시각화에 쓰되 상태 전이는 단순 attitude/thrust 모델이다.
- 논문 Fig. 5/6의 정확한 플랫폼 경로 방정식은 본문에 공개되어 있지 않다. 따라서 `trajectories.py`는 10 m x 10 m 공간 안에서 line/sine/arc/zigzag 8개 train, 4개 test 경로를 명시적으로 근사한다.
- 논문 observation은 `{p, v, p_p}`이고, 현재 `PaperLandingEnv` 기본값도 9차원 paper observation이다. 예전 모델 재평가용으로는 `--observation-mode extended`를 사용할 수 있다.
- Table I의 `beta=0.99`는 논문 식의 KL 가중치 표기와 discount 표기가 혼재되어 보인다. 현재 코드는 비교 안정성을 위해 `gamma=0.99`로 반영하고, `kl_beta`는 별도 작은 regularization 값으로 유지한다.

## 논문식 산출물 생성

8개 train 경로와 4개 test 경로의 3D 플랫폼 trajectory:

```bash
.venv/bin/python scripts/make_paper_figures.py --out-dir artifacts/paper_aligned/figures
```

논문 기준 평가, 3D trajectory, rollout GIF, HTML report를 한 번에 생성:

```bash
.venv/bin/python scripts/run_paper_suite.py \
  --algo heuristic \
  --episodes 1 \
  --record-split test \
  --out-dir artifacts/paper_aligned
```

학습된 모델을 비교할 때:

```bash
.venv/bin/python scripts/run_paper_suite.py \
  --algo meta_sac \
  --model artifacts/paper_models/meta_sac_50000_steps.pt \
  --episodes 5 \
  --record-split all \
  --out-dir artifacts/paper_aligned_meta_sac
```

## 비교 시 주의

기존 `artifacts/final_report`는 paper-aligned 파라미터 반영 전 결과다. 논문 수치와 비교하려면 새 `PaperLandingEnv` 기본값, 즉 paper observation/action/reward/threshold 조건으로 모델을 다시 학습하고 `artifacts/paper_aligned*/report/index.html`을 기준으로 봐야 한다.
