# MDP v0.1 구현 업데이트

아래 기존 협업 문서와 충돌하는 경우 이 절의 규격을 우선합니다.

- 실제 경로는 `env/diet_env.py`, `agents/diet_agent.py`이며 `.py` 구조를 유지합니다.
- State는 `[weight, lean_mass, bmr, ema_intake, remaining_days]`인 float32 배열입니다.
- EMA는 정확한 7일 평균이 아닙니다. 초기값은 초기 TDEE이며 매일 `EMA += (intake - EMA) / 7`입니다.
- 초기 체중 80 kg, 제지방 60 kg, BMR 1666 kcal/day, PAL 1.4, TDEE 2332.4 kcal/day입니다.
- 행동 섭취량은 초기 TDEE × `[0.7, 0.8, 1.0, 1.1]`로 에피소드 내 고정입니다.
- 체지방 변화는 `0.9 * (intake - tdee) / 7700`, 제지방 변화는 `0.1 * (intake - tdee) / 1800`입니다.
- 목표 적응량은 `clip(0.2 * max(0, 당일 시작 TDEE - 갱신된 EMA), 0, 250)`입니다.
- 적응량은 목표까지의 차이에 증가 시 0.05, 회복 시 0.10을 곱해 갱신합니다.
- 다음 BMR은 `370 + 21.6 * 새 제지방량 - 새 적응량`입니다.
- 지방량과 적응량은 관측으로부터 복원 가능합니다. 별도의 숨은 식단 이력은 사용하지 않습니다.
- 90일은 과제 자체의 종료이므로 `terminated=True`, `truncated=False`입니다.
- 보상은 `(이전 지방량 - 새 지방량) / 0.1 - beta * (새 적응량 / 250)**2`이며 기본 beta=1입니다. DQN과 실행법은 README 6~8절을 참고합니다.
- `info.tdee`는 당일 시작 소비량, 신체 상태는 당일 종료 값입니다. `next_tdee`는 다음 날 소비량입니다.
- 기존 CSV 8열은 유지합니다. 추가 진단 값은 info에만 있으며 CSV 저장 시 LOG_COLUMNS로 선택해야 합니다.
- 고정 비교군은 일반 감량 행동 1을 반복합니다(1865.92 kcal/day). 과거 -450 kcal 규격을 대체합니다.
- `DietEnv(adaptation_enabled=False)`로 추가 적응만 끌 수 있습니다. 체성분 기반 BMR 변화는 유지됩니다.
- 계수는 실험용 가정이며 모델 검증과 민감도 분석이 필요합니다. 기본 신체 조건은 고정입니다.
- 결과 폴더는 저장소 기준 경로이며 config import만으로 생성하지 않습니다. 추후 저장 코드에서 생성합니다.

저장소 루트에서 검증:

```bash
python -m unittest discover -s tests -v
```

DQN 에이전트와 `experiments/run_rl.py` 학습·평가 루프를 구현했습니다. 실행별 결과 폴더에 CSV와 모델을 저장합니다. `plot_results.py`는 학습/정책 그래프를 생성합니다. `run_baseline.py`는 아직 빈 파일입니다.

---

# HowToCode.md — 코드 작성 및 협업 규격서

본 문서는 3인 팀(팀원 A, B, C)이 병렬로 개발하고 GitHub로 협업하기 위한 **공통 코드 작성 규칙과 데이터 입출력 규격**입니다. 충돌(`Merge Conflict`)과 연동 오류를 줄이기 위해 모든 코드는 아래 기준을 따릅니다.

### 규모가 작으므로 clone 후 로컬(cpu)에서도 어렵지 않게 수행이 가능합니다.

---

## 1. 병렬 협업 원칙

1. **선(先) 규격 확정**: 환경(`Env`), 에이전트(`Agent`), 시각화(`Plot`)를 순서대로 기다리지 않고, `config.py`와 상태·행동·로그 형식을 기준으로 각자 동시에 작업합니다.
2. **가짜 데이터 활용**:
   - **팀원 B**는 실제 환경 완성 전까지 `envs/dummy_env.py` 또는 표준 환경으로 학습 루프를 먼저 검증합니다.
   - **팀원 C**는 실제 로그 생성 전까지 `experiments/generate_mock_logs.py`가 만든 CSV로 그래프 및 평가 지표 코드를 먼저 완성합니다.
3. **담당 파일 분리**: 세 명이 같은 파일을 동시에 수정하지 않도록 담당 영역을 구분합니다.
   - **팀원 A**: `envs/diet_env.ipynb`, `experiments/run_baseline.ipynb`
   - **팀원 B**: `agents/dqn_agent.ipynb`, `experiments/run_rl.ipynb`
   - **팀원 C**: `experiments/plot_results.ipynb`, `results/`, `README.md`
   - **공통 상수/경로**: `config.py` (변경 시 팀원 간 공유 후 반영)

---

## 2. 네이밍 및 기본 스타일 규칙

- **변수 / 함수 이름**: `snake_case` 사용 (예: `body_weight`, `lean_mass`, `current_bmr`, `calc_reward`)
- **클래스 이름**: `PascalCase` 사용 (예: `DietEnv`, `DummyDietEnv`, `DQNAgent`, `QNetwork`)
- **상수 이름**: `UPPER_SNAKE_CASE` 사용 (예: `SIMULATION_DAYS`, `STATE_DIM`, `ACTION_DIM`)
- **상수 하드코딩 금지**: 시뮬레이션 기간(90일), 초기 체중/제지방량/BMR, 행동별 칼로리 변화량, 로그 파일 경로 등은 가급적 `config.py`에서 불러와 사용합니다.
- **시드 고정**: 실험 비교가 공정하도록 `config.SEED`를 활용해 난수 시드를 고정할 수 있게 작성합니다.

---

## 3. 공통 데이터 입출력 규격

### ① 행동 공간 (Action Space — 이산 4가지)
환경의 `step(action)`에 전달하는 행동은 `0`부터 `3`까지의 정수(`int`)를 사용합니다.

| Action ID | 이름(`ACTION_NAMES`) | 의미 | 기준 칼로리 변화(`ACTION_KCAL_DELTA`) |
| :---: | :--- | :--- | :---: |
| `0` | `strong_cut` | 강한 감량 식단 | 유지 칼로리 - 600 kcal |
| `1` | `moderate_cut` | 일반 감량 식단 | 유지 칼로리 - 300 kcal |
| `2` | `maintain` | 유지 식단 | 유지 칼로리 + 0 kcal |
| `3` | `refeed` | 리피드(대사 회복) 식단 | 유지 칼로리 + 300 kcal |

### ② 상태 공간 (State / Observation — 5차원 `np.float32`)
환경(`reset`, `step`)이 반환하는 상태 배열은 **길이 5의 `1D numpy.ndarray` (`dtype=np.float32`)**로 통일합니다.

- 인덱스 `0`: `weight` — 현재 체중 (`kg`)
- 인덱스 `1`: `lean_mass` — 현재 제지방량 (`kg`)
- 인덱스 `2`: `bmr` — 현재 기초대사량 (`kcal/day`, 대사 적응 반영)
- 인덱스 `3`: `avg_intake_7d` — 최근 7일 평균 섭취 칼로리 (`kcal/day`)
- 인덱스 `4`: `remaining_days` — 남은 시뮬레이션 일수 (`90.0`에서 시작해 `0.0`까지 감소)

```python
ex = np.array(
    [weight, lean_mass, bmr, avg_intake_7d, remaining_days],
    dtype=np.float32,
)
```
### ③ 환경 메서드 반환 규격 (`Gymnasium` 스타일)
- `reset(seed=None, options=None)` → `(obs, info)` 반환
- `step(action)` → `(obs, reward, terminated, truncated, info)` 반환
  - `reward`: `float` 타입
  - `terminated`: 90일(`SIMULATION_DAYS`) 도달 시 `True`, 그 외 `False`
  - `truncated`: `False`
  - `info`: 기록용 딕셔너리 (`day`, `weight`, `lean_mass`, `bmr`, `tdee`, `intake_kcal`, `action`, `reward` 포함 권장)

### ④ 실험 결과 로그 규격 (`results/*.csv`)
결과 데이터는 **CSV 파일로 저장·전달**하는 것을 기본 규격으로 합니다. 팀원 A(`baseline_log.csv`)와 팀원 B(`rl_log.csv`)가 결과를 CSV로 저장하면, 팀원 C(`plot_results.py`)가 해당 CSV를 읽어 평가 지표 계산과 그래프 시각화에 활용합니다.

- **저장 경로**: `config.BASELINE_LOG_PATH`, `config.RL_LOG_PATH` (`results/` 폴더 하위)
- **인코딩 / 개행**: `encoding="utf-8"`, `newline=""`
- **컬럼 순서 (`config.LOG_COLUMNS`)**:
  1. `day` (`1` ~ `90`)
  2. `weight` (`kg`)
  3. `lean_mass` (`kg`)
  4. `bmr` (`kcal/day`)
  5. `tdee` (`kcal/day`)
  6. `intake_kcal` (`kcal/day`)
  7. `action` (`0` ~ `3`)
  8. `reward` (`float`)

---

## 4. Git / GitHub 작업 약속

1. `main` 브랜치에는 동작이 확인된 코드만 합칩니다.
2. 각자 작업 브랜치(`feat/env`, `feat/dqn`, `feat/vis` 등)에서 작업합니다.
3. 커밋 메시지는 접두사를 붙여 짧고 명확하게 작성합니다.
   - `feat:` 새 기능 추가
   - `fix:` 버그 수정
   - `exp:` 실험 조건/하이퍼파라미터 수정
   - `docs:` 문서 및 주석 수정
4. PR(Pull Request)을 올릴 때는 어떤 파일을 바꿨는지, 실행/테스트 여부를 간단히 적습니다.

---

## 5. 코드 작성 예시 (규격 준수용)

### ① 환경(`envs/diet_env.py`) 반환 예시
```python
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import config


class DietEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(config.ACTION_DIM)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(config.STATE_DIM,),
            dtype=np.float32,
        )

    def _get_obs(self) -> np.ndarray:
        return np.array(
            [
                self.weight,
                self.lean_mass,
                self.bmr,
                self.avg_intake_7d,
                float(self.remaining_days),
            ],
            dtype=np.float32,
        )
### ② 결과 로그(`results/*.csv`) 저장 및 읽기 예시

```python
import csv
import config

# 저장 예시 (팀원 A / 팀원 B)
with open(config.BASELINE_LOG_PATH, mode="w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(config.LOG_COLUMNS)
    writer.writerow([
        day,
        weight,
        lean_mass,
        bmr,
        tdee,
        intake_kcal,
        action,
        reward,
    ])

# 읽기 예시 (팀원 C)
with open(config.BASELINE_LOG_PATH, mode="r", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = list(reader)
```
---

## 6. PR(합치기) 전 간단 체크리스트

- [ ] `config.py`의 상수(`STATE_DIM`, `ACTION_DIM`, `SIMULATION_DAYS`, `LOG_COLUMNS`, 경로 상수 등)를 임포트해 사용했는가?
- [ ] 상태 배열(`obs`)의 길이가 `5`이고 `dtype`이 `np.float32`인가?
- [ ] 행동(`action`)이 `0`, `1`, `2`, `3` 중 하나인가?
- [ ] 저장된 CSV 파일의 경로, 인코딩(`utf-8`), 컬럼 순서와 이름이 `config.LOG_COLUMNS`와 일치하는가?
- [ ] 임시 테스트 코드나 불필요한 출력문(`print` 남발)이 남아 있지 않은가?
