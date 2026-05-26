# 최종 산출물

최종본은 `artifacts/capstone_research_final/` 아래에 모았다.

| 항목 | 경로 |
|---|---|
| 국문 결과 보고서 | `artifacts/capstone_research_final/CAPSTONE_REPORT_KO.md` |
| 심화 분석 | `artifacts/capstone_research_final/analysis/RESEARCH_ANALYSIS_KO.md` |
| HTML 리포트 | `artifacts/capstone_research_final/package/index.html` |
| Excel 결과표 | `artifacts/capstone_research_final/package/final_results.xlsx` |
| 전체 요약 | `artifacts/capstone_research_final/package/summary.csv` |
| task별 결과 | `artifacts/capstone_research_final/package/by_task.csv` |
| raw 평가 결과 | `artifacts/capstone_research_final/package/raw_eval.csv` |
| 핵심 분석 그래프 | `artifacts/capstone_research_final/analysis/` |
| 3D trajectory/GIF | `artifacts/capstone_research_final/package/assets/` |

최종 실험은 raw action PPO/DDPG/TD3/SAC 135k 비교, SAC/Meta-SAC guided warm-start, SAC fine-tuning ablation, Residual RL 20k 비교로 구성했다.

핵심 결론은 다음과 같다.

- raw action을 직접 출력하는 순수 PPO/DDPG/TD3/SAC 135k는 strict landing threshold 기준 성공률 0%였다.
- 순수 RL 중 SAC가 test 평균 최종 거리 1.990 m로 가장 좋은 접근 성능을 보였다.
- SAC-BC-Extended와 Meta-SAC-BC-Extended는 extended observation과 guided warm-start로 unseen test 100% 성공을 달성했다.
- Residual RL 구조에서는 PPO/DDPG/TD3/SAC 모두 unseen test 100% 성공을 달성했다.
- Residual RL 안에서는 SAC가 평균 최종 거리 0.121 m로 가장 정밀했고, TD3가 0.131 m로 뒤를 이었다.
- 따라서 이동 플랫폼 상 UAV 착륙에서는 알고리즘 선택뿐 아니라 관측 설계, guided exploration, residual control 구조가 성공률을 결정한다.

해석상 주의:

- Residual RL은 순수 model-free RL 성능 비교가 아니라, 안정화 controller prior를 포함한 hybrid control 개선안이다.
- 순수 알고리즘 성능 비교는 raw action PPO/DDPG/TD3/SAC 135k 결과를 기준으로 해석한다.
- 논문 Fig.4 같은 순수 baseline 그래프에 더 가깝게 만들려면 residual controller를 쓰기보다 reward shaping, curriculum, terminal reward, exploration 조건을 공통으로 튜닝한 뒤 다시 비교해야 한다.
