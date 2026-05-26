# 종합설계 최종 결과 요약

최신 결과는 `artifacts/capstone_research_final/`에 정리했다.

주요 산출물:

- 국문 보고서: `artifacts/capstone_research_final/CAPSTONE_REPORT_KO.md`
- 심화 분석: `artifacts/capstone_research_final/analysis/RESEARCH_ANALYSIS_KO.md`
- HTML 리포트: `artifacts/capstone_research_final/package/index.html`
- Excel 결과표: `artifacts/capstone_research_final/package/final_results.xlsx`
- 요약 CSV: `artifacts/capstone_research_final/package/summary.csv`
- 3D trajectory/GIF: `artifacts/capstone_research_final/package/assets/`

실험 구성:

- Raw Action RL 135k: PPO, DDPG, TD3, SAC가 pitch/roll/yaw-rate/thrust를 직접 출력
- Guided SAC/Meta-SAC: extended observation과 behavior-cloning warm-start 적용
- SAC fine-tuning ablation: demo replay와 actor anchor가 성공률을 유지하는지 확인
- Residual RL 20k: 안정화 controller 위에 PPO/DDPG/TD3/SAC가 residual action만 학습

핵심 결론:

- 순수 PPO/DDPG/TD3/SAC 135k는 논문식 착륙 threshold 기준 성공률 0%였다.
- 순수 RL 중 SAC가 test 평균 최종 거리 기준 가장 좋은 접근 성능을 보였다.
- SAC-BC-Extended와 Meta-SAC-BC-Extended는 train/test 100% 성공을 달성했다.
- Residual RL에서는 PPO/DDPG/TD3/SAC 네 알고리즘 모두 unseen test 100% 성공을 달성했다.
- 성공을 위해서는 학습 step만 늘리는 것보다 관측 설계, guided exploration, residual control 구조가 더 결정적이었다.

주의: Residual RL은 순수 RL 알고리즘이 단독으로 착륙을 학습했다는 뜻이 아니라, 기존 안정화 controller 위에서 RL이 residual 보정만 학습한 hybrid control 결과다. 순수 알고리즘 비교는 raw action 135k 결과를 기준으로 보고, residual 결과는 성공률 확보를 위한 제어 구조 개선안으로 해석한다.
