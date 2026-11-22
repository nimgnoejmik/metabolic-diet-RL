# HowToCode.md — 코드 작성 및 협업 규격서

본 문서는 3인 팀(팀원 A, B, C)이 병렬로 개발하고 GitHub로 협업하기 위한 **공통 코드 작성 규칙과 데이터 입출력 규격**입니다. 충돌(`Merge Conflict`)과 연동 오류를 줄이기 위해 모든 코드는 아래 기준을 따릅니다.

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
## 4. Git / GitHub 작업 약속
- **main 브랜치에는 동작이 확인된 코드만 합칩니다.
- **각자 작업 브랜치(feat/env, feat/dqn, feat/vis 등)에서 작업합니다.
- **커밋 메시지는 접두사를 붙여 짧고 명확하게 작성합니다.
- 
- **feat: 새 기능 추가
- **fix: 버그 수정
- **exp: 실험 조건/하이퍼파라미터 수정
- **docs: 문서 및 주석 수정

## PR(Pull Request)을 올릴 때는 어떤 파일을 바꿨는지, 실행/테스트 여부를 간단히 적습니다.
