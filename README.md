# metabolic-diet-RL
대사 적응 식단 제어 RL

# 대사 적응 기반 동적 식단 제어 강화학습 프로젝트

다이어트 과정에서 발생하는 대사 적응(기초대사량·에너지 소비량 감소) 현상을 반영한 90일 시뮬레이션 환경에서, 강화학습 기반 동적 식단 제어와 기존 고정 칼로리 식단의 성능을 비교하는 팀 프로젝트입니다.

## 처음이라면 docs/HowToCode.md부터 읽기!

## 1. 프로젝트 개요
- **시뮬레이션 기간**: 90일 (1일 = 1스텝)
- **핵심 목표**: 칼로리 제한에 따른 에너지 소비량 감소 및 체성분 변화를 모사하고, 고정 칼로리 식단(비교군)과 강화학습 식단 제어(실험군)의 결과를 비교 분석
- **식단 행동 구성**
  - 강한 감량 식단
  - 일반 감량 식단
  - 유지 식단
  - 리피드(대사 회복) 식단
  
## 2. 설치 및 실행 방법

### 필수 패키지 설치
터미널에서 아래 명령어로 필요한 라이브러리를 설치합니다.
```bash
pip install -r requirements.txt
```

### 실행 순서
1. **고정 칼로리 식단(비교군) 실행**
   ```bash
   python experiments/run_baseline.py
   ```
2. **강화학습 에이전트 학습 및 실행**
   ```bash
   python experiments/run_rl.py
   ```
3. **저장된 실험 CSV를 이용한 결과 비교 및 그래프 생성**
   ```bash
   python -m experiments.compare_experiments
   ```
   - 프로젝트 최상위 폴더에서 실행합니다.
   - `results/`에 고정 식단 CSV 1개, DQN 실험 CSV 5개, Double DQN CSV 1개가 있어야 합니다.
   - 원본 실험 CSV와 학습 코드를 변경하지 않고 `docs/analysis/`에 그래프와 결과표를 저장합니다.
   - `baseline_log.csv`가 이미 존재한다면 고정 식단을 다시 실행할 필요는 없습니다.

## 3. 실제 실험 결과 및 시각화

팀원 A의 고정 식단 결과와 팀원 B의 DQN·Double DQN **90일 평가 CSV**를 이용하여 결과를 비교했습니다. 분석 순서는 **① DQN 학습 조건 5개 비교 → ② Double DQN 단독 분석 → ③ 고정 식단·대표 DQN·Double DQN 종합 비교**입니다.

> **데이터 해석 유의사항:** 아래 CSV는 학습 도중의 에피소드별 기록이 아니라, 학습 완료 후 수행한 **90일 평가 결과**입니다. Epsilon 감소 곡선은 팀원 B의 설정값으로 계산한 곡선이며 실제 학습 보상이나 Loss의 변화 그래프가 아닙니다.

### 3.1. DQN 하이퍼파라미터 5개 실험 비교

| 실험 조건 | 학습률 (Learning Rate) | Epsilon 감소율 | 결과 CSV |
|---|---:|---:|---|
| 기본 DQN | 0.001 | 0.990 | `rl_base_lr1e-3_dec0.990.csv` |
| Epsilon 빠른 감소 | 0.001 | 0.975 | `rl_fast_dec_lr1e-3_dec0.975.csv` |
| Epsilon 느린 감소 | 0.001 | 0.995 | `rl_slow_dec_lr1e-3_dec0.995.csv` |
| 높은 학습률 | 0.003 | 0.992 | `rl_high_lr_lr3e-3_dec0.992.csv` |
| 낮은 학습률 | 0.0003 | 0.992 | `rl_low_lr_lr3e-4_dec0.992.csv` |

![DQN 5개 조건의 Epsilon 감소 곡선](docs/analysis/01_dqn_epsilon_decay.png)

**분석:** 5개 조건은 학습률과 Epsilon 감소율이 달랐으나, 저장된 90일 평가 CSV에서는 모두 **최종 체중 71.51 kg, 체중 감량 8.49 kg, 누적 보상 47.306**으로 동일했습니다. 다섯 정책 모두 90일 동안 강한 감량 행동을 선택했습니다. 따라서 **최종 평가 결과가 같다는 사실만** 확인할 수 있으며, 학습 속도·안정성까지 같았다고 판단할 수는 없습니다.

- [DQN 체성분 변화 비교](docs/analysis/02_dqn_body_changes.png)
- [DQN 보상·BMR 비교](docs/analysis/03_dqn_reward_bmr.png)
- [DQN 5개 실험 결과표](docs/analysis/04_dqn_settings_summary.csv)

### 3.2. Double DQN 단독 분석

![Double DQN의 행동 선택과 섭취 칼로리](docs/analysis/05_double_dqn_action_intake.png)

Double DQN은 90일 동안 **강한 감량 76일, 일반 감량 13일, 유지 0일, 리피드 1일**을 선택했습니다. 기본 DQN이 강한 감량 행동만 반복한 것과 달리, Double DQN은 일부 날짜에 식단을 전환했습니다.

- [Double DQN 체중·지방량·제지방량·BMR 변화](docs/analysis/06_double_dqn_body_changes.png)
- [Double DQN 에너지·대사 적응·보상 분석](docs/analysis/07_double_dqn_energy_reward.png)

### 3.3. 고정 식단 vs 기본 DQN vs Double DQN 종합 비교

DQN 5개 실험의 최종 평가 결과가 동일하여, 대표 모델로 **기본 설정 DQN**(`rl_base_lr1e-3_dec0.990.csv`)을 사용했습니다.

| 평가 지표 (90일) | 고정 식단 | 기본 DQN | Double DQN |
|---|---:|---:|---:|
| 최종 체중 (kg) | 74.54 | 71.51 | 72.11 |
| 체중 감량 (kg) | 5.46 | 8.49 | 7.89 |
| 지방 감소량 (kg) | 3.70 | 5.76 | 5.35 |
| 제지방 감소량 (kg) | 1.76 | 2.73 | 2.54 |
| 최종 BMR (kcal/일) | 1,565.41 | 1,509.60 | 1,530.50 |
| 누적 보상 | 32.77 | 47.31 | 43.77 |

![세 가지 식단의 90일 결과 종합 비교](docs/analysis/08_three_diet_comparison.png)

**분석:** 현재 저장된 90일 평가 결과에서 기본 DQN의 체중·지방 감소량과 누적 보상이 가장 컸습니다. 그러나 제지방 손실과 BMR 감소도 더 컸으므로, 감량량만으로 식단의 우수성을 단정할 수 없습니다. Double DQN은 일부 날짜에 식단을 변경했지만, 이것만으로 대사 적응을 더 잘 제어했다고 결론 내릴 수는 없습니다.

![지방 감소량과 제지방 감소량 비교](docs/analysis/13_fat_vs_lean_loss.png)

**계산 및 비교 시 유의사항**
- 지방량은 CSV의 `weight - lean_mass`로 계산한 **모델 내 추정 지방량**입니다.
- 추가 대사 적응량은 현재 제지방량으로 추정한 BMR과 실제 기록된 BMR의 차이를 이용해 계산했습니다.
- 고정 식단은 하루 약 **1,882.4 kcal**를 섭취하며, 고정 식단 CSV의 `action=1`은 식별용 값으로 **DQN의 행동 1(일반 감량)과 의미가 다릅니다**. 행동 선택 비교에서는 고정 식단을 제외했습니다.
- 기본 DQN의 학습은 300에피소드, Double DQN은 400에피소드로 조건이 같지 않습니다. 현재 결과만으로 **알고리즘 자체의 우열**을 확정할 수 없습니다.

**추가 분석 자료:** 섭취 칼로리 계단형 변화, 대사 적응량, 일별 에너지 적자, 지방·제지방 감량 구성, 행동 선택 분포 등 전체 그래프와 결과표는 [`docs/analysis/`](docs/analysis/)에서 확인할 수 있습니다.

### 3.4. 결과 재생성

```bash
python -m experiments.compare_experiments
```

기존 `results/*.csv`를 읽어서 `docs/analysis/`에 PNG 그래프 14개와 요약 CSV 2개를 생성합니다. 모델을 다시 학습하지 않고 원본 실험 CSV도 변경하지 않습니다.

### 3.5. DQN 학습 안정화 · `reward_beta` · Soft Update + Best-Checkpoint 최종 검증

1차 실험(`β = 1`)에서 확인된 초기 손실 폭주(`1,747 / 11,751`)와 강한 감량 고정 수렴 문제를 해결하기 위해 에이전트 안정화(**상태 정규화 · `SmoothL1Loss` · 기울기 클리핑 · 타깃 동기화 주기 조정 / Soft Update $\tau=0.005$ · Best-Checkpoint**)를 적용하고, `β = 1, 5, 10` 구간에서 재검증했습니다.

| `β` | 고정 식단 | 안정화 전 Double DQN | 안정화 후 (Hard-Last) | **Soft Update ($\tau=0.005$) + Best-Checkpoint** |
| :---: | :---: | :---: | :---: | :---: |
| **`1`** (감량 중심) | `32.77` | `47.31` | **`47.31`** | — (이미 최적 수렴) |
| **`5`** (전환 경계) | `15.87` | `6.44` | `10.85` | **`+17.40`** (고정 식단 역전, `[82, 0, 0, 8]`) |
| **`10`** (대사 보호, 3-시드) | `-5.26` | `-11.81` (`s42`) | `+4.97 ± 5.17` | **`+9.74 ± 2.87`** (평균 약 2배 ↑ · 분산 절반 ↓) |

- **대사 적응 ON/OFF Ablation (`β = 10`)**: 대사 적응 OFF 시 `[90, 0, 0, 0]` 고정 vs ON 시 `[47, 13, 24, 6]` 동적 조합으로 유동 식단의 인과성을 직접 입증했습니다.
- **시점별 행동 진화 (`0/50/150/300ep`)**: `.pt` 모델 파라미터 저장·재로딩 평가에서 `Ep 0 (-7.06) → Ep 50 (-45.39, 극단 절식) → Ep 150 (+3.08, 리피드 발견) → Ep 300 (+8.35, 리피드 18일 · 지방 3.75 kg)`의 학습 진화를 확인했습니다.
- **상세 문서 및 그래프**:
  - 코드 수정 전·후 비교 · 개념 치트시트 · 전체 검증: [`docs/dqn_stabilization_notes.md`](docs/dqn_stabilization_notes.md)
  - 파라미터 통합 가이드 · 고정 에너지 배분 설명: [`docs/reward_beta_eval.md`](docs/reward_beta_eval.md)

![Soft Update + Best-Checkpoint 개선 결과](results/stabilized_eval/soft_best_ckpt/soft_best_comparison.png)

## 4. 임시 데이터 기반 시각화 및 평가 지표 검증

실제 학습 로그가 생성되기 전에도 시각화 및 평가 지표 계산 기능을 검증할 수 있도록 임시 CSV 생성 코드를 작성했습니다.

### 4.1. 임시 데이터 생성

```bash
python -m experiments.generate_mock_logs
```

생성 파일:
- `results/mock_logs/baseline_log.csv`
- `results/mock_logs/rl_log.csv`

각 CSV는 90일 분량이며, `config.LOG_COLUMNS`의 8개 컬럼을 따릅니다.

### 4.2. 그래프 및 평가 지표 생성

```bash
python -m experiments.plot_results results/mock_logs
```

생성 파일:
- `csv_comparison.png`: 체중, 제지방량, BMR, 섭취 칼로리, 누적 보상 등의 비교 그래프
- `csv_metrics.json`: 체중 감량량, 제지방 감소량, BMR 변화량, 총섭취 칼로리 등의 평가 지표

### 4.3. 자동 테스트

```bash
python -m unittest discover -s tests -v
```

검증 결과:
- 임시 CSV 생성 확인
- 비교 그래프 및 평가 지표 JSON 생성 확인
- C 담당 자동 테스트 5개 통과

※ 임시 데이터는 개발 초기의 시각화 및 계산 기능 검증용으로, 실제 강화학습 결과가 아닙니다. 현재의 실제 실험 결과는 위 3절에서 별도로 분석합니다.

