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
3. **비교 결과 그래프 생성**
   ```bash
   python experiments/plot_results.py
   ```

## 3. 실험 결과
> 실험 진행 후 비교 그래프(`results/` 폴더 이미지) 및 평가 지표를 업데이트가 필요합니다.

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

※ 임시 데이터는 시각화 및 계산 기능 검증용이며, 실제 강화학습 결과가 아닙니다. 실제 학습 로그 생성 후 동일한 기능으로 최종 결과를 검증할 예정입니다.

