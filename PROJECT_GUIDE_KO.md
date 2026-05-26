# MuJoCo 자율착륙 재현 프로젝트 가이드

이 문서는 이 프로젝트를 공부하면서 읽기 위한 지도입니다. 현재 코드는 원본 GitHub 예제를 그대로 실행하는 구조가 아니라, 논문을 재현하기 쉽게 새 구조를 얹은 상태입니다.

종합설계 최종 결과 요약은 `artifacts/capstone_research_final/CAPSTONE_REPORT_KO.md`를 보면 됩니다.
최종 HTML/Excel 패키지는 `artifacts/capstone_research_final/package/index.html`, `artifacts/capstone_research_final/package/final_results.xlsx`입니다.

## 1. 전체 구조

```text
Mujoco_autonomous_drone_landing/
├── README.md                         # 원본 저장소 설명
├── PROJECT_GUIDE_KO.md               # 지금 읽고 있는 한국어 프로젝트 지도
├── requirements.txt                  # 새 실험 환경 의존성
├── Autonomous_...pdf                 # 재현 대상 논문 PDF
│
├── mujoco/                           # 원본 GitHub 예제의 MuJoCo 환경 코드/모델
│   ├── drone_v1.py                   # 원본 vector observation PPO 환경
│   ├── drone_v2.py                   # 원본 camera+vector observation 환경
│   ├── mujoco_env.py                 # 원본 mujoco_py 기반 Env
│   └── assets/Drone_ver_1.0/         # 드론/차량 XML, STL mesh
│
├── train_test_/                      # 원본 GitHub 예제의 학습/평가 스크립트
│   ├── PPO_train.py
│   ├── PPO_train_custom-v3.py
│   └── PPO_check.py
│
├── src/meta_landing/                 # 우리가 새로 만든 논문 재현용 코드
│   ├── paper_config.py               # 논문 Table I/시뮬레이션 기준 상수
│   ├── trajectories.py               # 논문식 이동 플랫폼 task 분포
│   ├── mujoco_loader.py              # 로컬 mujoco 폴더와 PyPI mujoco 충돌 해결
│   ├── envs/landing_env.py           # Gymnasium + 최신 MuJoCo 착륙 환경
│   ├── envs/paper_landing_env.py     # 논문식 pitch/roll/yaw/thrust 환경
│   ├── algorithms/                   # 직접 구현한 SAC/Meta-SAC 코드
│   └── rl/meta_modules.py            # Meta-RL용 ContextEncoder, AdapterNetwork
│
├── scripts/                          # 실행 스크립트
│   ├── inspect_tasks.py              # train/test 궤적 목록 확인
│   ├── smoke_env.py                  # 환경이 도는지 빠른 확인
│   ├── train_baseline.py             # PPO/DDPG/TD3/SAC baseline 학습
│   ├── record_baseline_rollout.py    # SB3 baseline rollout GIF/3D trajectory 생성
│   ├── make_capstone_report.py       # 종합설계 국문 결과 보고서 생성
│   ├── train_paper.py                # 직접 구현 SAC/Meta-SAC 학습
│   ├── evaluate_paper.py             # 직접 구현 모델 평가
│   ├── record_paper_rollout.py       # 논문식 환경 rollout GIF 생성
│   ├── make_paper_figures.py         # 8개 train/4개 test 3D trajectory 생성
│   ├── run_paper_suite.py            # 평가/그림/영상/report 일괄 생성
│   ├── make_paper_report.py          # 그래프/HTML 리포트 생성
│   ├── make_final_package.py         # 최종 Excel/HTML 패키지 생성
│   ├── evaluate_policy.py            # 모델 평가 후 CSV 저장
│   ├── summarize_results.py          # 여러 CSV를 요약
│   └── record_rollout.py             # 성공 착륙 GIF 생성
│
├── tests/                            # 최소 단위 테스트
│   ├── test_trajectories.py
│   ├── test_landing_env.py
│   └── test_meta_modules.py
│
└── artifacts/capstone_research_final/ # 종합설계 최종 연구 산출물
```

## 2. 원본 코드와 새 코드의 역할

### 원본 GitHub 코드

`mujoco/`와 `train_test_/`는 원본 저장소에서 가져온 코드입니다.

원본 코드는 `gym + mujoco_py + Stable-Baselines3 PPO` 방식이고, README도 `site-packages/gym/envs` 안에 직접 복사하는 예전 방식을 설명합니다. 현재 시스템의 Python 3.12와 최신 MuJoCo에서는 그대로 실행하기 어렵습니다.

그래서 원본 코드는 다음 용도로 사용합니다.

- 드론/차량 MuJoCo XML과 STL mesh 재사용
- 착륙 박스, 드론 body collision 이름 참고
- 기존 보상 함수와 성공 조건 아이디어 참고
- 기존 PPO 코드는 참고용이며, 새 실험의 중심은 아님

### 새 재현 코드

`src/meta_landing/` 아래가 지금부터 우리가 공부하고 발전시킬 코드입니다.

새 코드의 목표는 논문 구조를 한 번에 전부 복사하는 것이 아니라, 다음 순서로 재현하는 것입니다.

1. 이동 플랫폼 궤적 task 분포 만들기
2. MuJoCo 착륙 환경을 최신 Gymnasium API로 만들기
3. PPO/DDPG/TD3/SAC baseline 비교하기
4. ContextEncoder를 붙여 task latent `z` 만들기
5. AdapterNetwork를 붙여 policy output layer를 task별로 바꾸기
6. 최종적으로 논문식 Meta-RL 비교 결과 만들기

## 3. 논문 개념과 코드 대응표

| 논문 개념 | 코드 위치 | 현재 상태 |
|---|---|---|
| 이동 플랫폼 trajectory가 task | `src/meta_landing/trajectories.py` | 구현됨 |
| train task 8개, test task 4개 | `paper_style_tasks()` | 구현됨 |
| 논문 Table I 파라미터 | `src/meta_landing/paper_config.py` | 구현됨 |
| 관측 `p, v, p_p` | `PaperLandingEnv(observation_mode="paper")._obs()` | 구현됨 |
| 행동 `pitch, roll, yaw, thrust` | `PaperLandingEnv.step()` | 구현됨 |
| 보상 함수 `r1/r2`, `c1,c2,c3` | `PaperLandingEnv._reward()` | 논문식으로 정렬 |
| 성공률/return 비교 | `scripts/evaluate_policy.py`, `scripts/summarize_results.py` | 구현됨 |
| PPO/DDPG/TD3 비교 | `scripts/train_baseline.py` | Stable-Baselines3 legacy 비교 |
| 직접 구현 SAC | `src/meta_landing/algorithms/sac.py` | 구현됨 |
| latent context encoder `q(z|c)` | `src/meta_landing/algorithms/meta_sac.py` | 학습 루프와 연결됨 |
| adapter network | `src/meta_landing/algorithms/meta_sac.py` | actor output head와 연결됨 |
| Meta-RL 전체 학습 루프 | `scripts/train_paper.py --algo meta_sac` | smoke 실행 검증됨 |

중요한 점: `scripts/train_baseline.py`는 Stable-Baselines3를 사용하는 legacy 비교용입니다. 종합설계에서 직접 구현 코드로 설명할 메인은 `src/meta_landing/algorithms/`와 `scripts/train_paper.py`입니다.

## 4. 핵심 파일 설명

### `src/meta_landing/trajectories.py`

논문은 플랫폼의 움직임을 task로 봅니다. 이 파일은 그 task들을 코드로 정의합니다.

핵심 클래스:

- `PlatformTask`: 하나의 플랫폼 궤적
- `position(t)`: 시간 `t`에서 플랫폼 위치 반환
- `velocity(t)`: 시간 `t`에서 플랫폼 속도 반환
- `sample(hz)`: 궤적을 일정 주파수로 샘플링

핵심 함수:

- `paper_style_tasks()`: train 8개, test 4개 task 생성
- `tasks_by_split("train")`: train task만 반환
- `tasks_by_split("test")`: test task만 반환
- `task_lookup(name)`: 이름으로 task 찾기

현재 task 종류:

- `line`: 직선 이동
- `sine`: 사인 곡선 이동
- `arc`: 곡선/원호 이동
- `zigzag`: 좌우 흔들림 이동

### `src/meta_landing/paper_config.py`

논문 Table I과 시뮬레이션 설명에서 확인되는 값을 상수로 모은 파일입니다.

포함된 주요 값:

- 질량 `m = 1.5 kg`
- 중력 `g = 9.8 m/s^2`
- 관성 `J = diag[0.01, 0.01, 0.02]`
- action 범위 `theta_d, phi_d, psi_dot_d = [-pi/12, pi/12]`
- thrust 범위 `f_d = [13.7, 15.7]`
- threshold `th0 = [0.15, 0.15, 0.12]`
- reward constants `c1,c2,c3 = 40,5,5`
- learning rate `0.0002`
- 시뮬레이션 공간 `10 m x 10 m x 8 m`
- landing board `90 cm x 60 cm x 11 mm`

상세 대응표는 `docs/PAPER_ALIGNMENT_KO.md`를 보세요.

### `src/meta_landing/envs/landing_env.py`

초기 검증용 velocity-action 환경입니다. 현재 논문 기준 비교의 중심은 `PaperLandingEnv`입니다.

핵심 클래스:

- `DroneLandingEnv(gym.Env)`

관측값은 총 25차원입니다.

```text
drone_pos(3)
drone_vel(3)
platform_pos(3)
platform_vel(3)
relative_pos(3)
relative_vel(3)
euler angle(3)
previous_action(4)
```

현재 action은 4차원입니다.

```text
[vx, vy, vz, yaw_rate]
```

논문 기준 실험에서는 이 환경이 아니라 아래의 `paper_landing_env.py`를 사용합니다.

### `src/meta_landing/envs/paper_landing_env.py`

논문식 재현의 메인 환경입니다. action을 다음처럼 해석합니다.

```text
[pitch_d, roll_d, yaw_rate_d, thrust_d]
```

기본 관측은 논문식 9차원입니다.

```text
drone_pos(3)
drone_vel(3)
platform_pos(3)
```

예전 25차원 관측으로 저장된 모델을 재평가해야 하면 `--observation-mode extended`를 사용합니다.

정확한 RotorS/Gazebo 동역학은 아니지만, Table I의 mass/gravity/action/thrust/threshold/reward constant를 반영하고, pitch/roll이 수평 가속도를 만들고 thrust가 수직 가속도를 만드는 단순 attitude/thrust 모델입니다. 종합설계 설명에서는 이 파일을 “논문 MDP와 파라미터를 MuJoCo 환경에 맞게 정렬한 부분”으로 보면 됩니다.

### `src/meta_landing/algorithms/`

외부 RL 라이브러리 호출이 아니라 직접 작성한 알고리즘 코드입니다.

- `replay_buffer.py`: off-policy replay buffer
- `networks.py`: Gaussian policy, Q-network, target network update
- `sac.py`: 직접 구현한 Soft Actor-Critic
- `meta_sac.py`: ContextEncoder와 AdapterNetwork를 결합한 Meta-SAC

중요 함수:

- `reset()`: episode 초기화, task 선택
- `step(action)`: action 적용, 드론 위치 업데이트, reward 계산
- `_obs()`: 25차원 관측 생성
- `_reward()`: 착륙 보상 계산
- `_metrics()`: 성공 여부, 거리, 충돌 여부 계산
- `_sync_mujoco()`: 내부 단순 상태를 MuJoCo 시각화 상태에 반영
- `render()`: 640x480 RGB 이미지 생성

### `src/meta_landing/rl/meta_modules.py`

논문에서 제안한 Meta-RL의 핵심 부품입니다. 현재 `src/meta_landing/algorithms/meta_sac.py`의 학습 루프와 연결되어 있고, context 기반 latent `z`와 adapter output head 실험에 사용됩니다.

`ContextEncoder`

- 논문 식으로는 `q(z | c)` 역할
- context `c = (s, a, r, s')` 묶음을 받아 latent task variable `z`의 Gaussian mean/log_std를 예측
- `kl_to_unit_gaussian()`은 논문 KL regularization 항에 해당

`AdapterNetwork`

- transition context를 보고 policy output layer의 weight/bias를 예측
- 논문에서 task-specific output layer를 adapter가 예측한다는 아이디어에 대응

### `src/meta_landing/mujoco_loader.py`

이 프로젝트에는 원본 폴더 이름이 `mujoco/`입니다. 그런데 최신 MuJoCo Python 패키지도 import 이름이 `mujoco`입니다.

즉 루트에서 `import mujoco`를 하면 원래는 외부 패키지가 아니라 로컬 폴더가 잡히는 문제가 생깁니다. 이 파일은 그 충돌을 피해서 진짜 PyPI `mujoco` 패키지를 가져오게 해줍니다.

## 5. 실행 스크립트 설명

### task 목록 보기

```bash
.venv/bin/python scripts/inspect_tasks.py
```

train/test 궤적 이름, 시작점, 끝점을 출력합니다.

### 환경 빠른 확인

```bash
.venv/bin/python scripts/smoke_env.py
```

휴리스틱 action으로 한 episode를 돌려서 환경이 정상 실행되는지 확인합니다.

### baseline 학습

```bash
.venv/bin/python scripts/train_baseline.py --algo sac --timesteps 30000 --seed 0 --device cpu --out-dir models/exp_small
```

`--algo`는 다음 중 하나입니다.

```text
ppo, ddpg, td3, sac
```

현재 학습된 모델은 `models/exp_small/`에 있습니다.

### 직접 구현 논문식 SAC/Meta-SAC 학습

```bash
.venv/bin/python scripts/train_paper.py \
  --algo sac \
  --timesteps 8000 \
  --learning-starts 1000 \
  --reward-scale 1.0 \
  --observation-mode paper \
  --out-dir artifacts/paper_models \
  --log artifacts/paper_results/sac_train_8k.csv
```

`--algo`는 다음 중 하나입니다.

```text
sac, meta_sac, adapter_meta_sac
```

학습된 모델은 `artifacts/paper_models/`에 저장됩니다. 새 학습 실행부터는 같은 폴더에 `*_manifest.json`도 저장되어 실행 인자, 환경 파라미터, train/test task 목록, 모델/로그 경로를 다시 확인할 수 있습니다.

### 직접 구현 모델 평가

```bash
.venv/bin/python scripts/evaluate_paper.py \
  --algo sac \
  --model artifacts/paper_models/sac_8000_steps.pt \
  --split test \
  --episodes 2 \
  --observation-mode paper \
  --out artifacts/paper_results/sac_test_8k.csv
```

### 논문식 8개/4개 플랫폼 경로 그림 생성

```bash
.venv/bin/python scripts/make_paper_figures.py --out-dir artifacts/paper_aligned/figures
```

생성 파일:

```text
artifacts/paper_aligned/figures/train_platform_trajectories_3d.png
artifacts/paper_aligned/figures/test_platform_trajectories_3d.png
artifacts/paper_aligned/figures/train_platform_trajectories.csv
artifacts/paper_aligned/figures/test_platform_trajectories.csv
```

### 직접 구현 모델 영상 생성

```bash
.venv/bin/python scripts/record_paper_rollout.py \
  --algo heuristic \
  --task test_arc_wide \
  --out artifacts/paper_videos/heuristic_paper_test_arc_wide.gif \
  --trajectory-csv artifacts/paper_videos/heuristic_paper_test_arc_wide.csv \
  --trajectory-plot artifacts/paper_videos/heuristic_paper_test_arc_wide_3d.png
```

### 논문 기준 suite 일괄 생성

평가 CSV, 8개 train/4개 test 3D 경로, rollout GIF, 3D 착륙 trajectory, HTML report를 한 번에 만듭니다.

```bash
.venv/bin/python scripts/run_paper_suite.py \
  --algo heuristic \
  --episodes 1 \
  --record-split test \
  --out-dir artifacts/paper_aligned
```

학습 모델을 평가할 때는:

```bash
.venv/bin/python scripts/run_paper_suite.py \
  --algo meta_sac \
  --model artifacts/paper_models/meta_sac_50000_steps.pt \
  --episodes 5 \
  --record-split all \
  --out-dir artifacts/paper_aligned_meta_sac
```

### 직접 구현 결과 리포트 생성

```bash
.venv/bin/python scripts/make_paper_report.py \
  artifacts/paper_results/heuristic_test_smoke.csv \
  artifacts/paper_results/sac_test_8k.csv \
  --videos artifacts/paper_videos/heuristic_paper_test_arc_wide.gif \
  --figures artifacts/paper_aligned/figures/train_platform_trajectories_3d.png \
  --out-dir artifacts/paper_report
```

리포트:

```text
artifacts/paper_report/index.html
```

### 모델 평가

```bash
.venv/bin/python scripts/evaluate_policy.py \
  --algo sac \
  --model models/exp_small/sac_landing_30000_steps.zip \
  --split test \
  --episodes 5 \
  --out results/exp_small_sac.csv
```

평가 결과 CSV에는 task별 성공 여부, 거리, return이 들어갑니다.

### 결과 요약

```bash
.venv/bin/python scripts/summarize_results.py results/exp_small_*.csv --out results/summary.csv
```

여러 CSV를 합쳐 알고리즘별 성공률, 평균 거리, 평균 return을 계산합니다.

### 착륙 영상 만들기

```bash
.venv/bin/python scripts/record_rollout.py \
  --algo sac \
  --model models/exp_small/sac_landing_30000_steps.zip \
  --task test_line_mid \
  --out videos/sac_test_line_mid_success.gif
```

GIF가 `videos/`에 저장됩니다.

## 6. 결과 파일 보는 법

현재 가장 보기 쉬운 파일은 다음 HTML입니다.

```text
results/view_report.html
```

VS Code에서 HTML preview가 안 되면 로컬 서버를 켜고 브라우저에서 봅니다.

```bash
python3 -m http.server 8765 --bind 127.0.0.1
```

그 다음 브라우저:

```text
http://127.0.0.1:8765/results/view_report.html
```

## 7. 지금까지 나온 실험 결과

주의: 아래 표는 paper-aligned 파라미터 반영 전의 초기 velocity-action 결과입니다. 논문 Table I 기준과 비교할 때는 `docs/PAPER_ALIGNMENT_KO.md`와 `scripts/run_paper_suite.py`로 새로 생성한 결과를 사용해야 합니다.

조건:

- 각 RL 알고리즘 30,000 timesteps
- seed 0
- train task 8개
- unseen test task 4개
- 단순화된 velocity-action 환경

요약:

| Algo | Train Success | Test Success | Test Mean Distance | Test Return |
|---|---:|---:|---:|---:|
| PPO | 0.0% | 0.0% | 1.371 | -572.4 |
| DDPG | 87.5% | 75.0% | 0.367 | -127.6 |
| TD3 | 50.0% | 75.0% | 0.777 | -153.9 |
| SAC | 75.0% | 75.0% | 0.420 | 331.0 |
| Heuristic | 62.5% | 100.0% | 0.356 | 264.7 |

주의: 이 결과는 논문 최종 결과가 아니라, 우리가 만든 첫 단순화 환경에서 baseline 파이프라인이 작동한다는 초기 실험입니다.

최종 논문식 action 환경 실험 결과는 다음 문서를 보세요.

```text
docs/FINAL_RESULTS_KO.md
artifacts/final_report/index.html
```

## 8. 현재 완료된 구현과 다음 개선

현재 완료된 항목:

1. 논문식 train/test trajectory task split
2. Table I 기반 `PAPER_PARAMS`
3. `[pitch, roll, yaw_rate, thrust]` action을 쓰는 `PaperLandingEnv`
4. 논문식 `{p, v, p_p}` 9차원 observation mode
5. 논문식 reward threshold와 `c1,c2,c3`
6. transition context `(s, a, r, s')`를 사용하는 `ContextEncoder`
7. 직접 구현 SAC, Meta-SAC, Adapter-Meta-SAC
8. PPO/DDPG/TD3 baseline 비교
9. 성공률/거리/return CSV, HTML report, 착륙 GIF 생성
10. 8개 train/4개 test 3D trajectory 산출
11. SAC 계열 automatic entropy tuning
12. 학습 실행 manifest JSON 저장

다음 개선 후보:

1. paper-aligned 조건에서 SAC/Meta-SAC/Adapter-Meta-SAC 장기 재학습
2. behavior cloning warm-start 의존도 줄이기
3. reward normalization 또는 Q-target clipping으로 장기 fine-tuning 안정화
4. PPO/DDPG/TD3에도 동일한 curriculum/warm-start 조건을 적용해 더 공정하게 비교
5. 논문처럼 train group 1 / train group 2 / ablation 결과를 분리
6. 여러 seed 반복 실험과 평균/표준편차 표 추가

## 9. 공부할 때 추천 읽기 순서

처음부터 코드 전체를 보려고 하면 헷갈립니다. 이 순서로 읽는 게 좋습니다.

1. `PROJECT_GUIDE_KO.md`
2. `docs/PAPER_ALIGNMENT_KO.md`
3. `src/meta_landing/paper_config.py`
4. `src/meta_landing/trajectories.py`
5. `src/meta_landing/envs/paper_landing_env.py`
6. `scripts/run_paper_suite.py`
7. `src/meta_landing/algorithms/sac.py`
8. `src/meta_landing/algorithms/meta_sac.py`
9. `src/meta_landing/rl/meta_modules.py`
10. 원본 참고용 `mujoco/drone_v1.py`
11. 논문 Section III, IV
