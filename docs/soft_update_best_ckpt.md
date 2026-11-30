# Soft Target Update (Polyak) + Best-Checkpoint 개선 정리

기존 `feat/reward-beta-eval`의 1차 안정화(입력 정규화 · `SmoothL1Loss` · 기울기 클리핑 · `target_sync_freq=200`) 이후 남아 있던 두 가지 한계 — **① `β = 5` 후반 정책 퇴화(고정 식단 미역전)**, **② `β = 10` 시드 간 분산(`±5.17`)** — 를 직접 해결하기 위해 적용한 추가 개선 사항과 검증 결과입니다.

---

## 1. 핵심 개념 쉬운 설명

### ① Soft Target Update (Polyak Averaging, $\tau = 0.005$)
- **기존 방식 (Hard Sync)**: `200`스텝마다 `target_net`을 `q_net`으로 한 번에 100% 덮어씀 → 갱신 시점마다 목표 Q값이 뚝뚝 끊기며 변동.
- **개선 방식 (Soft Update)**: 매 학습 스텝마다 타깃 네트워크를 **`0.5%`($\tau = 0.005$)씩 부드럽게** 이동:
  $$\theta_{\text{target}} \leftarrow (1 - \tau)\,\theta_{\text{target}} + \tau\,\theta_{\text{behavior}}$$
- **쉬운 비유**: 채점 기준표를 가끔 한 번에 확 바꾸는 대신, 매일 아주 조금씩 자연스럽게 최신화하는 방식.

```python
# agents/doubleDQN_agent.py (tau=None이면 기존 Hard Sync와 100% 동일하게 동작)
if self.tau is not None:
    with torch.no_grad():
        for target_p, local_p in zip(self.target_net.parameters(), self.q_net.parameters()):
            target_p.data.mul_(1.0 - self.tau).add_(local_p.data, alpha=self.tau)
elif self.step_count % self.target_sync_freq == 0:
    self.target_net.load_state_dict(self.q_net.state_dict())
```

### ② Best-Checkpoint 저장 (`eval_every = 10`)
- **기존 문제**: Off-policy DQN은 학습 중반에 좋은 정책을 찾았다가도 탐험이 줄어든 마지막 에피소드(`300ep`)에서 일시적으로 성능이 떨어지는 현상(후반 정책 퇴화)이 발생.
- **개선 방식**: 10에피소드마다 탐험 없는 평가(`ε = 0.0`)를 돌려 **역대 최고 평가 보상을 기록한 가중치(`best_state_dict`)를 보관**하고, 학습 종료 후 최고 가중치로 최종 90일 평가를 수행.
- **쉬운 비유**: 마지막 날 컨디션이 흔들려도, 모의고사 중 가장 성적이 좋았던 답안을 최종 제출하는 방식.

---

## 2. 검증 결과 요약

### ① 전 구간(`β = 1, 5, 10`) 3자 비교 (`SEED = 42`, 300 에피소드)

![Soft+Best 3자 비교](../results/stabilized_eval/soft_best_ckpt/soft_three_way_comparison.png)

| `β` | 고정 식단 | 단일 DQN (Soft+Best) | Double DQN (Soft+Best) | 행동 분포 (`단일` vs `Double`) |
| :---: | :---: | :---: | :---: | :--- |
| **`1`** (감량 중심) | `+32.77` | **`+47.31`** (지방 `5.76 kg`) | **`+47.31`** (지방 `5.76 kg`) | `[90, 0, 0, 0]` vs `[90, 0, 0, 0]` |
| **`5`** (전환 경계) | `+15.87` | **`+18.01`** (지방 `4.51 kg`) | **`+17.40`** (지방 `5.15 kg`) | `[70, 0, 19, 1]` vs `[82, 0, 0, 8]` |
| **`10`** (대사 보호) | `-5.26` | **`+9.41`** (지방 `3.07 kg`) | **`+6.00`** *(3-시드 **`+9.74 ± 2.87`**)* | `[33, 31, 5, 21]` vs `[26, 42, 0, 22]` |

### ② 기존 약점 2곳 개선 비교 (`β = 5` & `β = 10` 3-시드)

![Soft Update + Best-Checkpoint 개선 비교](../results/stabilized_eval/soft_best_ckpt/soft_best_comparison.png)

| 검증 항목 | 고정 식단 | 이전 (Hard-Last) | **개선 (Soft + Best-Ckpt)** | 변화 |
| :--- | :---: | :---: | :---: | :--- |
| **`β = 5` (Double DQN)** | `+15.87` | `+10.85` (미역전) | **`+17.40`** (`ep 270`, `[82,0,0,8]`) | **고정 식단 역전 · 전 구간 RL 승리** |
| **`β = 10` (Double 3-시드)** | `-5.26` | `+4.97 ± 5.17` | **`+9.74 ± 2.87`** | **평균 약 2배 ↑ · 표준편차 44% ↓** |
| └ `Seed 42 / 43 / 44` | — | `+10.18 / -2.08 / +6.83` | **`+6.00 / +10.27 / +12.96`** | **3/3 시드 모두 강한 양수** |

---

## 3. 핵심 해석 및 Q&A 유의사항

1. **유동 식단의 실질적 우위 입증 (`β = 5` & `β = 10`)**
   - `β = 5`에서는 단일/Double DQN 모두 고정 식단(`3.70 kg`)보다 **지방을 더 많이 빼면서도(`4.51 ~ 5.15 kg`) 누적 보상도 더 높게(`+18.01 / +17.40`)** 달성했습니다.
   - `β = 10`에서는 고정 식단(`-5.26`)이 무너질 때 3개 시드 모두 리피드(19~27일)를 활용해 안정적인 양수(`+9.74 ± 2.87`)를 달성했습니다.
2. **단일 DQN vs Double DQN 비교 해석**
   - Soft Update + Best-Checkpoint까지 동일하게 적용하면 단일 DQN과 Double DQN이 **서로 비등한 최상위 성능**에 도달합니다(`SEED=42` 기준 단일 DQN이 소폭 높고, Double DQN 3-시드 평균은 `+9.74`).
   - 이는 행동 공간이 4개뿐인 소규모 MDP에서는 Q값 과대평가보다 **타깃 안정화(Soft Update)와 후반 퇴화 방지(Best-Checkpoint)**가 성능에 더 큰 영향을 미치기 때문입니다.

---

## 4. 재현 방법

```bash
# beta=5 및 beta=10 (3-시드) Soft Update + Best-Checkpoint 실행
python -u -m experiments.eval_soft_best_ckpt

# 고정 식단 vs 단일 DQN vs Double DQN 3자 비교 실행
python -u -m experiments.eval_soft_best_ckpt --three-way

# 저장된 CSV만 읽어 그래프만 빠르게 재생성
python -u -m experiments.eval_soft_best_ckpt --plot-only
python -u -m experiments.eval_soft_best_ckpt --three-way --plot-only
```
