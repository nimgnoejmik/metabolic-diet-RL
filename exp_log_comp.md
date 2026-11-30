dummy:
[Episode   1/300] Total Reward:   29.93 | Epsilon: 0.990
[Episode  50/300] Total Reward:   44.33 | Epsilon: 0.605
[Episode 100/300] Total Reward:   46.53 | Epsilon: 0.366
[Episode 150/300] Total Reward:   52.49 | Epsilon: 0.221
[Episode 200/300] Total Reward:   59.35 | Epsilon: 0.134
[Episode 250/300] Total Reward:   62.50 | Epsilon: 0.081
[Episode 300/300] Total Reward:   49.77 | Epsilon: 0.050

기본:
[Episode   1/300] Reward:   18.81 | Avg Loss: 1746.781 | Epsilon: 0.990
[Episode  50/300] Reward:   27.07 | Avg Loss:    0.505 | Epsilon: 0.605
[Episode 100/300] Reward:   34.91 | Avg Loss:    0.144 | Epsilon: 0.366
[Episode 150/300] Reward:   38.17 | Avg Loss:    0.093 | Epsilon: 0.221
[Episode 200/300] Reward:   40.87 | Avg Loss:    0.095 | Epsilon: 0.134
[Episode 250/300] Reward:   45.01 | Avg Loss:    0.045 | Epsilon: 0.081
[Episode 300/300] Reward:   47.00 | Avg Loss:    0.018 | Epsilon: 0.050

doublqDQN:
[Double DQN | Ep   1/400] Reward:   18.81 | Avg Loss: 11751.522 | Eps: 0.992
[Double DQN | Ep  50/400] Reward:   21.44 | Avg Loss:    0.476 | Eps: 0.669
[Double DQN | Ep 100/400] Reward:   33.90 | Avg Loss:    1.882 | Eps: 0.448
[Double DQN | Ep 150/400] Reward:   40.84 | Avg Loss:    0.339 | Eps: 0.300
[Double DQN | Ep 200/400] Reward:   42.72 | Avg Loss:    0.020 | Eps: 0.201
[Double DQN | Ep 250/400] Reward:   44.88 | Avg Loss:    0.044 | Eps: 0.134
[Double DQN | Ep 300/400] Reward:   44.57 | Avg Loss:    0.056 | Eps: 0.090
[Double DQN | Ep 350/400] Reward:   40.94 | Avg Loss:    0.062 | Eps: 0.060
[Double DQN | Ep 400/400] Reward:   43.95 | Avg Loss:    0.045 | Eps: 0.050

===========================================================
요약 비교: 
dummy (300ep)              | 최근50ep평균보상:   56.51 | 최근50ep평균손실:        - | 

basic_dqn (300ep)          | 최근50ep평균보상:   43.76 | 최근50ep평균손실:    0.044 | 

double_dqn (400ep)         | 최근50ep평균보상:   43.09 | 최근50ep평균손실:    0.053 | 

----------------------------------------------------
조건 다양화 실험 

실험 시작: base_lr1e-3_dec0.990 | lr=0.001, decay=0.99

============================================================
[Ep   1/300] Reward:   18.81 | Avg Loss: 1746.781 | Epsilon: 0.990
[Ep  50/300] Reward:   27.07 | Avg Loss:    0.505 | Epsilon: 0.605
[Ep 100/300] Reward:   34.91 | Avg Loss:    0.144 | Epsilon: 0.366
[Ep 150/300] Reward:   38.17 | Avg Loss:    0.093 | Epsilon: 0.221
[Ep 200/300] Reward:   40.87 | Avg Loss:    0.095 | Epsilon: 0.134
[Ep 250/300] Reward:   45.01 | Avg Loss:    0.045 | Epsilon: 0.081
[Ep 300/300] Reward:   47.00 | Avg Loss:    0.018 | Epsilon: 0.050

실험 시작: slow_dec_lr1e-3_dec0.995 | lr=0.001, decay=0.995

============================================================
[Ep   1/300] Reward:   18.81 | Avg Loss: 1746.781 | Epsilon: 0.995
[Ep  50/300] Reward:    2.85 | Avg Loss:    0.226 | Epsilon: 0.778
[Ep 100/300] Reward:   29.51 | Avg Loss:    0.355 | Epsilon: 0.606
[Ep 150/300] Reward:   29.01 | Avg Loss:    0.241 | Epsilon: 0.471
[Ep 200/300] Reward:   34.23 | Avg Loss:    0.190 | Epsilon: 0.367
[Ep 250/300] Reward:   39.87 | Avg Loss:    0.046 | Epsilon: 0.286
[Ep 300/300] Reward:   41.40 | Avg Loss:    0.021 | Epsilon: 0.222

실험 시작: fast_dec_lr1e-3_dec0.975 | lr=0.001, decay=0.975

============================================================
[Ep   1/300] Reward:   18.81 | Avg Loss: 1746.781 | Epsilon: 0.975
[Ep  50/300] Reward:   35.81 | Avg Loss:    0.781 | Epsilon: 0.282
[Ep 100/300] Reward:   40.44 | Avg Loss:    0.665 | Epsilon: 0.080
[Ep 150/300] Reward:   43.52 | Avg Loss:    0.150 | Epsilon: 0.050
[Ep 200/300] Reward:   44.43 | Avg Loss:    0.089 | Epsilon: 0.050
[Ep 250/300] Reward:   44.36 | Avg Loss:    0.079 | Epsilon: 0.050
[Ep 300/300] Reward:   45.27 | Avg Loss:    0.015 | Epsilon: 0.050

실험 시작: low_lr_lr3e-4_dec0.992 | lr=0.0003, decay=0.992

============================================================
[Ep   1/300] Reward:   18.81 | Avg Loss: 2743.517 | Epsilon: 0.992
[Ep  50/300] Reward:   26.76 | Avg Loss:   73.590 | Epsilon: 0.669
[Ep 100/300] Reward:   30.70 | Avg Loss:    0.890 | Epsilon: 0.448
[Ep 150/300] Reward:   27.95 | Avg Loss:    1.036 | Epsilon: 0.300
[Ep 200/300] Reward:   35.67 | Avg Loss:    0.282 | Epsilon: 0.201
[Ep 250/300] Reward:   39.21 | Avg Loss:    0.148 | Epsilon: 0.134
[Ep 300/300] Reward:   43.47 | Avg Loss:    0.030 | Epsilon: 0.090

실험 시작: high_lr_lr3e-3_dec0.992 | lr=0.003, decay=0.992

============================================================
[Ep   1/300] Reward:   18.81 | Avg Loss: 1311.789 | Epsilon: 0.992
[Ep  50/300] Reward:   26.87 | Avg Loss:    0.168 | Epsilon: 0.669
[Ep 100/300] Reward:   36.16 | Avg Loss:    0.168 | Epsilon: 0.448
[Ep 150/300] Reward:   40.16 | Avg Loss:    0.210 | Epsilon: 0.300
[Ep 200/300] Reward:   42.72 | Avg Loss:    0.038 | Epsilon: 0.201
[Ep 250/300] Reward:   44.88 | Avg Loss:    0.074 | Epsilon: 0.134
[Ep 300/300] Reward:   44.57 | Avg Loss:    0.020 | Epsilon: 0.090

============================================================
실험 요약 비교

============================================================
- base_lr1e-3_dec0.990         | 최근50ep평균보상:   45.10 | 최근50ep평균손실:    0.040 | 평가보상:   47.31 | 행동분포: {0: 90, 1: 0, 2: 0, 3: 0}
- slow_dec_lr1e-3_dec0.995     | 최근50ep평균보상:   40.05 | 최근50ep평균손실:    0.060 | 평가보상:   47.31 | 행동분포: {0: 90, 1: 0, 2: 0, 3: 0}
- fast_dec_lr1e-3_dec0.975     | 최근50ep평균보상:   45.38 | 최근50ep평균손실:    0.051 | 평가보상:   47.31 | 행동분포: {0: 90, 1: 0, 2: 0, 3: 0}
- low_lr_lr3e-4_dec0.992       | 최근50ep평균보상:   41.23 | 최근50ep평균손실:    0.104 | 평가보상:   47.31 | 행동분포: {0: 90, 1: 0, 2: 0, 3: 0}
- high_lr_lr3e-3_dec0.992      | 최근50ep평균보상:   43.81 | 최근50ep평균손실:    0.144 | 평가보상:   47.31 | 행동분포: {0: 90, 1: 0, 2: 0, 3: 0}

------------------------------------------------------------------------
reward_beta 조정 실험 

실험 시작: beta_0.1 | reward_beta=0.1

============================================================
[beta=0.1 | Ep   1/300] Reward:   19.81 | Avg Loss: 1747.176 | Epsilon: 0.990
[beta=0.1 | Ep  50/300] Reward:   28.71 | Avg Loss:    1.719 | Epsilon: 0.605
[beta=0.1 | Ep 100/300] Reward:   36.60 | Avg Loss:    0.428 | Epsilon: 0.366
[beta=0.1 | Ep 150/300] Reward:   41.27 | Avg Loss:    0.100 | Epsilon: 0.221
[beta=0.1 | Ep 200/300] Reward:   44.95 | Avg Loss:    0.284 | Epsilon: 0.134
[beta=0.1 | Ep 250/300] Reward:   50.43 | Avg Loss:    0.249 | Epsilon: 0.081
[beta=0.1 | Ep 300/300] Reward:   55.58 | Avg Loss:    0.061 | Epsilon: 0.050

============================================================
실험 시작: beta_0.5 | reward_beta=0.5

============================================================
[beta=0.5 | Ep   1/300] Reward:   19.36 | Avg Loss: 1747.001 | Epsilon: 0.990
[beta=0.5 | Ep  50/300] Reward:   18.06 | Avg Loss:    0.492 | Epsilon: 0.605
[beta=0.5 | Ep 100/300] Reward:   34.67 | Avg Loss:    0.760 | Epsilon: 0.366
[beta=0.5 | Ep 150/300] Reward:   33.73 | Avg Loss:    0.749 | Epsilon: 0.221
[beta=0.5 | Ep 200/300] Reward:   45.40 | Avg Loss:    0.144 | Epsilon: 0.134
[beta=0.5 | Ep 250/300] Reward:   47.76 | Avg Loss:    0.085 | Epsilon: 0.081
[beta=0.5 | Ep 300/300] Reward:   51.87 | Avg Loss:    0.048 | Epsilon: 0.050

============================================================
실험 시작: beta_1.0 | reward_beta=1.0

============================================================
[beta=1.0 | Ep   1/300] Reward:   18.81 | Avg Loss: 1746.781 | Epsilon: 0.990
[beta=1.0 | Ep  50/300] Reward:   27.07 | Avg Loss:    0.505 | Epsilon: 0.605
[beta=1.0 | Ep 100/300] Reward:   34.91 | Avg Loss:    0.144 | Epsilon: 0.366
[beta=1.0 | Ep 150/300] Reward:   38.17 | Avg Loss:    0.093 | Epsilon: 0.221
[beta=1.0 | Ep 200/300] Reward:   40.87 | Avg Loss:    0.095 | Epsilon: 0.134
[beta=1.0 | Ep 250/300] Reward:   45.01 | Avg Loss:    0.045 | Epsilon: 0.081
[beta=1.0 | Ep 300/300] Reward:   47.00 | Avg Loss:    0.018 | Epsilon: 0.050

============================================================
실험 시작: beta_2.0 | reward_beta=2.0

============================================================
[beta=2.0 | Ep   1/300] Reward:   17.71 | Avg Loss: 1746.343 | Epsilon: 0.990
[beta=2.0 | Ep  50/300] Reward:    7.47 | Avg Loss:   64.775 | Epsilon: 0.605
[beta=2.0 | Ep 100/300] Reward:   27.24 | Avg Loss:    0.178 | Epsilon: 0.366
[beta=2.0 | Ep 150/300] Reward:   29.66 | Avg Loss:    0.150 | Epsilon: 0.221
[beta=2.0 | Ep 200/300] Reward:   34.20 | Avg Loss:    0.023 | Epsilon: 0.134
[beta=2.0 | Ep 250/300] Reward:   35.02 | Avg Loss:    0.143 | Epsilon: 0.081
[beta=2.0 | Ep 300/300] Reward:   36.04 | Avg Loss:    0.031 | Epsilon: 0.050

============================================================
REWARD_BETA 실험 요약 비교

============================================================
- beta= 0.1 | 최근50ep평균보상:   53.31 | 최근50ep평균손실:    0.094 | 평가보상:   56.50 | 행동분포: {0: 90, 1: 0, 2: 0, 3: 0}
- beta= 0.5 | 최근50ep평균보상:   49.52 | 최근50ep평균손실:    0.078 | 평가보상:   52.41 | 행동분포: {0: 90, 1: 0, 2: 0, 3: 0}
- beta= 1.0 | 최근50ep평균보상:   45.10 | 최근50ep평균손실:    0.040 | 평가보상:   47.31 | 행동분포: {0: 90, 1: 0, 2: 0, 3: 0}
- beta= 2.0 | 최근50ep평균보상:   36.43 | 최근50ep평균손실:    0.039 | 평가보상:   36.51 | 행동분포: {0: 83, 1: 7, 2: 0, 3: 0}

============================================================

베타 값 비교 실험:

-더블 dqn:

beta= 1.0 | double_dqn | 최근50ep보상:   45.74 | 최근50ep손실:    0.048 | 평가보상:   47.31 | 종료체중: 71.51kg | 행동분포: {0: 90, 1: 0, 2: 0, 3: 0}
beta= 5.0 | double_dqn | 최근50ep보상:    8.80 | 최근50ep손실:    0.085 | 평가보상:    6.44 | 종료체중: 71.51kg | 행동분포: {0: 90, 1: 0, 2: 0, 3: 0}
beta=10.0 | double_dqn | 최근50ep보상:  -23.47 | 최근50ep손실:    0.555 | 평가보상:  -44.65 | 종료체중: 71.51kg | 행동분포: {0: 90, 1: 0, 2: 0, 3: 0}

-기본 dqn:

beta= 1.0 | dqn        | 최근50ep보상:   45.10 | 최근50ep손실:    0.040 | 평가보상:   47.31 | 종료체중: 71.51kg | 행동분포: {0: 90, 1: 0, 2: 0, 3: 0}
beta= 5.0 | dqn        | 최근50ep보상:   11.82 | 최근50ep손실:    0.069 | 평가보상:    8.06 | 종료체중: 72.30kg | 행동분포: {0: 67, 1: 23, 2: 0, 3: 0}
beta=10.0 | dqn        | 최근50ep보상:   -2.18 | 최근50ep손실:    0.066 | 평가보상:    6.86 | 종료체중: 75.51kg | 행동분포: {0: 46, 1: 4, 2: 36, 3: 4}

-고정 식단:

beta= 1.0 | fixed      | 평가보상:   32.77 | 종료체중: 74.54kg | 행동분포: {1: 90}
beta= 5.0 | fixed      | 평가보상:   15.87 | 종료체중: 74.54kg | 행동분포: {1: 90}
beta=10.0 | fixed      | 평가보상:   -5.26 | 종료체중: 74.54kg | 행동분포: {1: 90}




