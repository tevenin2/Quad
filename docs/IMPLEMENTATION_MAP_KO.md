# 구현 지도: 논문 구성요소와 파일 대응

이 프로젝트의 새 구현은 `src/meta_landing/` 아래에 있습니다. 원본 GitHub 예제는 `mujoco/`, `train_test_/`에 보존되어 있고, 새 연구 코드는 논문 재현을 위해 별도로 정리했습니다.

## 핵심 파일

| 목적 | 파일 |
|---|---|
| 논문 Table I/시뮬레이션 기준 상수 | `src/meta_landing/paper_config.py` |
| 플랫폼 궤적 task 정의 | `src/meta_landing/trajectories.py` |
| 논문식 pitch/roll/yaw/thrust 환경 | `src/meta_landing/envs/paper_landing_env.py` |
| 기존 velocity-action 단순 환경 | `src/meta_landing/envs/landing_env.py` |
| replay buffer | `src/meta_landing/algorithms/replay_buffer.py` |
| PyTorch policy/critic network | `src/meta_landing/algorithms/networks.py` |
| 직접 구현 SAC + automatic entropy tuning | `src/meta_landing/algorithms/sac.py` |
| 직접 구현 ContextEncoder + Adapter Meta-SAC + automatic entropy tuning | `src/meta_landing/algorithms/meta_sac.py` |
| baseline/Meta-RL 학습 실행 + manifest 저장 | `scripts/train_paper.py` |
| 정책 평가 | `scripts/evaluate_paper.py` |
| 착륙 GIF 생성 | `scripts/record_paper_rollout.py` |
| 8개 train/4개 test 3D trajectory 생성 | `scripts/make_paper_figures.py` |
| 논문 기준 평가/그림/영상/report 일괄 생성 | `scripts/run_paper_suite.py` |
| 그래프/HTML 리포트 생성 | `scripts/make_paper_report.py` |

## 논문 개념 대응

| 논문 개념 | 구현 |
|---|---|
| Task distribution `p(tau)` | `paper_style_tasks()` |
| Observation `{p, v, p_p}` | `PaperLandingEnv(observation_mode="paper")._obs()` |
| Action `{theta_d, phi_d, psi_d, f_d}` | `PaperLandingEnv.step()` |
| Table I action/thrust/threshold constants | `PAPER_PARAMS` |
| Reward `r1/r2`, `c1,c2,c3` | `PaperLandingEnv._reward()` |
| Off-policy SAC inner loop | `SACAgent` |
| SAC entropy coefficient `alpha` | `automatic_entropy_tuning`, `target_entropy` |
| Context variable `z` | `ContextEncoder`, `MetaSACAgent` |
| Adapter output head | `AdapterGaussianPolicy`, `AdapterNetwork` |
| Train/test task split | `tasks_by_split("train")`, `tasks_by_split("test")` |
| 실험 재현 설정 기록 | `*_manifest.json` |

## 현재 재현 수준

현재 구현은 논문 구조와 Table I 파라미터를 최대한 맞춘 연구용 재현입니다. RotorS/Gazebo/PixHawk 수준의 실제 로봇 스택까지 복제하지는 않고, 기존 MuJoCo mesh를 사용한 단순화 attitude/thrust 동역학으로 학습/비교/시각화를 수행합니다.

새 학습 실행부터는 SAC 계열의 entropy coefficient를 자동 조정하고, 실행 인자/환경 파라미터/태스크 목록/모델 경로를 manifest JSON으로 저장합니다. 따라서 결과 CSV만 있을 때보다 재현 조건을 추적하기 쉽습니다.

파라미터 정렬 상세는 `docs/PAPER_ALIGNMENT_KO.md`를 기준으로 확인합니다.
