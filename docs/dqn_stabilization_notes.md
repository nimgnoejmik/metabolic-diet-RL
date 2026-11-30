# 코드 수정 사항 · DQN 학습 안정화 · 최종 실험 정리

기본 로그 경로 불일치 수정, DQN/Double DQN 학습 안정화(기존 코드 vs 수정 코드 비교 포함), 팀원용 핵심 개념 치트시트, 그리고 최종 검증 결과(3자 비교 · 학습 곡선 · 멀티 시드 · 대사 적응 Ablation · 시점별 행동 진화)를 한곳에 정리한 문서입니다.  
환경([`env/diet_env.py`](../env/diet_env.py))의 물리·보상 수식과 CSV 규격([`config.py`](../config.py))은 변경하지 않았습니다.

---

## 1. 팀원용 핵심 개념 치트시트 (발표 · Q&A용)

| 용어 | 쉬운 비유 | 의미 및 해석 |
| :--- | :--- | :--- |
| **보상 (Reward)** | **다이어트 성적표 점수** | 매일 환경이 매기는 점수(`지방 감량 가점(+) - 대사 저하 감점(-)`). 90일 합계(**누적 보상**)가 **높을수록 좋음** |
| **손실 (Loss)** | **예측 오차 크기** | 신경망이 예상한 미래 점수($Q$)와 실제 경험 기반 목표값($y$)의 차이. **0에 가깝고 안정적일수록 좋음** |
| **`SmoothL1Loss` (Huber)** | **충격 완화 손실함수** | 오차가 작을 땐 제곱(MSE)처럼 정밀하게, 클 땐 절댓값(L1)처럼 완만하게 처리해 손실 폭주 방지 |
| **기울기 클리핑 (`clip_grad_norm_`)** | **급발진 방지 브레이크** | 가중치를 수정하는 기울기 크기에 상한(`10.0`)을 걸어 한 스텝에 신경망이 망가지는 현상 차단 |
| **학습률 (`lr`)** | **한 걸음의 보폭** | 오답 시 가중치를 고치는 크기. 너무 작으면(`3e-4`) 느리고, 너무 크면(`3e-3`) 진동/보수화 → `1e-3` 최적 |
| **탐험 감쇠율 (`epsilon_decay`)** | **호기심 유지 기간** | 무작위 식단 탐험(`1.0 → 0.05`)을 줄이는 속도. 너무 빠르면(`0.975`) 리피드를 못 찾고 굳어짐 → `0.990` 최적 |
| **학습 곡선 (Learning Curve)** | **연습 성적 추이 그래프** | X축 = `Episode 1~300`, Y축 = 해당 에피소드의 **90일 누적 보상**(진한 선은 최근 20에피소드 이동평균) |

> 보상 파라미터(`reward_beta`)와 고정 에너지 배분(`90:10`) 상세 설명은 [`docs/reward_beta_eval.md`](reward_beta_eval.md)를 참고하세요.

---

## 2. 기존 문제 코드 vs 수정 코드 직접 비교 (교수님 · 코드 리뷰용)

[`agents/diet_agent.py`](../agents/diet_agent.py)와 [`agents/doubleDQN_agent.py`](../agents/doubleDQN_agent.py)에 동일하게 적용했습니다.

### ① 입력 상태 정규화 추가 (스케일 40배 차이 해소)
```python
# [Before] 원시 상태 [체중 ~80, 제지방 ~60, BMR ~1666, EMA ~2332, 남은일수 0~90] 그대로 입력
states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
next_states_t = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)

# [After] config 초기 기준값으로 나누어 ~[0, 1] 스케일로 정규화 (select_action, train_step 공통 적용)
self.state_scale = np.array(
    [config.INIT_WEIGHT, config.INIT_LEAN_MASS, config.INIT_BMR, config.INITIAL_TDEE, float(config.SIMULATION_DAYS)],
    dtype=np.float32,
)
states_t = torch.as_tensor(states / self.state_scale, dtype=torch.float32, device=self.device)
next_states_t = torch.as_tensor(next_states / self.state_scale, dtype=torch.float32, device=self.device)
```

### ② 손실 함수 교체 (`MSELoss → SmoothL1Loss`) + 기울기 클리핑 추가
```python
# [Before] 큰 TD 오차가 제곱되어 초기 손실 1,747 ~ 11,751 폭주
self.loss_fn = nn.MSELoss()
...
loss.backward()
self.optimizer.step()

# [After] Huber Loss + L2 노름 10.0 클리핑으로 초기 손실 0.077~0.081로 안정화
self.loss_fn = nn.SmoothL1Loss()
...
loss.backward()
torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), self.max_grad_norm)  # max_grad_norm=10.0
self.optimizer.step()
```

### ③ 타깃 네트워크 동기화 주기 확대 (`10 → 200`)
```python
# [Before] 90스텝 에피소드에서 10스텝마다 복사(에피소드당 9회) → Non-stationary target 심화
target_sync_freq: int = 10

# [After] 200스텝마다 복사(약 2.2에피소드당 1회) → 타깃 Q값 안정화
target_sync_freq: int = 200
```

---

## 3. 수정 및 추가된 파일 전체 목록

| 파일 | 유형 | 주요 내용 |
| :--- | :---: | :--- |
| [`agents/diet_agent.py`](../agents/diet_agent.py) | 수정 | 입력 상태 정규화, `SmoothL1Loss`, 기울기 클리핑, `target_sync_freq=200` |
| [`agents/doubleDQN_agent.py`](../agents/doubleDQN_agent.py) | 수정 | `DietAgent`와 동일한 안정화 3종 적용 |
| [`experiments/run_rl.py`](../experiments/run_rl.py) | 수정 | `--beta`, `--episodes`, `--output` CLI 인자 지원 추가 |
| [`experiments/doubleDQN_rl.py`](../experiments/doubleDQN_rl.py) | 수정 | 기본 출력 경로를 `results/doubleDQN_log.csv`로 분리 (`rl_log.csv` 덮어쓰기 방지) |
| [`experiments/eval_reward_beta.py`](../experiments/eval_reward_beta.py) | 추가 | 단일 DQN `reward_beta` 스윕 평가·시각화 |
| [`experiments/eval_double_dqn_comparison.py`](../experiments/eval_double_dqn_comparison.py) | 추가 | 고정 식단 · 단일 DQN · Double DQN 3자 비교 (`--plot-only` 지원) |
| [`experiments/eval_final_analysis.py`](../experiments/eval_final_analysis.py) | 추가 | 대사 적응 ON/OFF Ablation 및 `β=5, 10` 튜닝 비교 (`--plot-only` 지원) |
| [`experiments/eval_curves_and_seeds.py`](../experiments/eval_curves_and_seeds.py) | 추가 | `β=10` `lr`/`epsilon_decay` 학습 곡선 및 3-시드(`42, 43, 44`) 재현성 검증 (`--plot-only` 지원) |
| [`experiments/eval_checkpoints.py`](../experiments/eval_checkpoints.py) | 추가 | `0/50/150/300ep` 시점별 `.pt` 모델 저장·재로딩 평가 및 행동 진화 시각화 |
| [`tests/test_eval_reward_beta.py`](../tests/test_eval_reward_beta.py) | 추가 | 평가 스크립트 · `--plot-only` · 에이전트 안정화 기본값 단위 테스트 (전체 20개 통과) |

---

## 4. 최종 실험 검증 결과 요약

### ① 안정화 전·후 3자 비교 (`β = 1, 5, 10`, `300ep, lr=1e-3, decay=0.99, SEED=42`)

![안정화 후 3자 비교](../results/stabilized_eval/three_way_comparison.png)

| `β` | 고정 식단 | 단일 DQN (전 → **후**) | Double DQN (전 → **후**) | 안정화 Double DQN 행동 `[강/일/유/리]` |
| :---: | :---: | :---: | :---: | :--- |
| `1` | `32.77` | `47.31` → **`47.31`** | `47.31` → **`47.31`** | `[90, 0, 0, 0]` |
| `5` | `15.87` | `11.54` → **`12.24`** | `6.44` → **`10.85`** (`+4.41`) | `[87, 0, 0, 3]` |
| `10` | `-5.26` | `7.92` → `4.09` | `-11.81` → **`+10.18`** (**`+21.99`**) | **`[47, 13, 24, 6]`** |

### ② 학습률(`lr`) · 탐험 감쇠율(`ε`) 에피소드별 학습 곡선 (`β = 10`, `SEED = 42`)

![학습률 및 감쇠율 학습 곡선](../results/stabilized_eval/curves_and_seeds/lr_decay_curves.png)

- **학습률**: `1e-3` (**`+10.18`**) > `3e-4` (`+7.80`, 수렴 지연) > `3e-3` (`+2.60`, 과도 보수화)
- **감쇠율**: `0.990` (**`+10.18`**) > `0.995` (`+8.01`) > `0.975` (`+1.42`, 탐험 조기 종료)

### ③ 멀티 시드 재현성 검증 (`β = 10`, `SEED = 42, 43, 44`)

![멀티 시드 재현성 검증](../results/stabilized_eval/curves_and_seeds/multiseed_validation.png)

- **3-시드 평균 ± 표준편차**: **`+4.97 ± 5.17`** (고정 식단 `-5.26` 대비 평균 `+10.23` 우위, **3/3 시드 모두 고정 식단 상회** 및 4행동 동적 조합 학습)

### ④ 대사 적응 ON/OFF Ablation (`β = 10`, 안정화 Double DQN)

![대사 적응 ON/OFF Ablation](../results/stabilized_eval/ablation/ablation_comparison.png)

- **대사 적응 OFF**: `[90, 0, 0, 0]` (고정 강한 감량, 지방 `-6.84 kg`)
- **대사 적응 ON**: `[47, 13, 24, 6]` (`+10.18`, 유지 24일·리피드 6일 자동 도입) → **대사 적응이 존재할 때만 유동 식단이 유의미함을 직접 증명**

### ⑤ 학습 시점별 행동 진화 (`0 → 50 → 150 → 300ep`, `.pt` 체크포인트 재로딩)

![시점별 행동 진화](../results/stabilized_eval/checkpoints/checkpoint_progression.png)

- `Ep 0 (-7.06, 고정)` → `Ep 50 (-45.39, 극단 절식)` → `Ep 150 (+3.08, 유지·리피드 발견)` → `Ep 300 (+8.35, 리피드 18일 · 지방 3.75 kg)`

### ⑥ Soft Target Update ($\tau = 0.005$) + Best-Checkpoint 개선 검증

![Soft Update + Best-Checkpoint 개선 비교](../results/stabilized_eval/soft_best_ckpt/soft_best_comparison.png)

- **`β = 5` (고정 식단 `+15.87` 역전)**: 기존 Hard-Last(`+10.85`) → **`+17.40`** (`best ep 270`, `[82, 0, 0, 8]`)로 **`β = 1, 5, 10` 전 구간 RL 승리 달성**
- **`β = 10` (3-시드 평균 ↑ · 분산 ↓)**: 기존 Hard 3-시드(`+4.97 ± 5.17`) → **`+9.74 ± 2.87`** (`Seed 42: +6.00`, `Seed 43: +10.27`, `Seed 44: +12.96`)로 평균이 약 2배 오르고 표준편차는 절반 가까이 축소

---

## 5. 한계점 및 향후 개선 방향

- **고정 에너지 배분 (`90:10`)**: 적자 강도에 따라 근손실 비율이 커지는 비선형 체성분 분배 모델 도입
- **기간 · 행동 제한**: 감량 후 **30일 유지기(요요 검증)** 추가 및 연속 칼로리 제어(`Box` 액션) 확장 시 **PPO / Actor-Critic** 적용
- **통계 검증 확장**: 3-시드(`+9.74 ± 2.87`)에서 5~10개 이상 멀티 시드로 확장 검증
