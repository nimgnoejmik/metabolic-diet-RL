# config.py
import os

# 1. 재현성 및 시뮬레이션 기본 설정
SEED = 42
SIMULATION_DAYS = 90
STATE_DIM = 5    # [체중, 제지방량, 기초대사량(BMR), 섭취량 EMA, 남은 일수]
ACTION_DIM = 4   # 0: 강한감량, 1: 일반감량, 2: 유지, 3: 리피드

# 2. 가상 대상자 초기 신체 기준값 (팀원 A 환경 구현 기준)
INIT_WEIGHT = 80.0       # 초기 체중 (kg)
INIT_LEAN_MASS = 60.0    # 초기 제지방량 (kg)
INIT_BMR = 370.0 + 21.6 * INIT_LEAN_MASS        # 초기 기초대사량 (kcal)
ACTIVITY_FACTOR = 1.4   # 활동계수 (TDEE = BMR * ACTIVITY_FACTOR)

# 3. 식단 행동 정의
ACTION_NAMES = {
    0: "strong_cut",
    1: "moderate_cut",
    2: "maintain",
    3: "refeed"
}

# MDP v0.1: 행동의 섭취량은 초기 TDEE를 기준으로 고정한다.
ACTION_RATIOS = {0: -0.30, 1: -0.20, 2: 0.0, 3: 0.10}
INITIAL_TDEE = INIT_BMR * ACTIVITY_FACTOR
ACTION_KCAL_DELTA = {a: INITIAL_TDEE * ratio for a, ratio in ACTION_RATIOS.items()}

# 실험용 상태 전이 계수 (임상적으로 검증된 모델 상수가 아님)
EMA_ALPHA = 1.0 / 7.0
FAT_ENERGY_FRACTION = 0.9
FAT_ENERGY_DENSITY = 7700.0
LEAN_ENERGY_DENSITY = 1800.0
BMR_INTERCEPT = 370.0
BMR_LEAN_COEFFICIENT = 21.6
ADAPTATION_GAIN = 0.20
ADAPTATION_INCREASE_RATE = 0.05
ADAPTATION_RECOVERY_RATE = 0.10
MAX_ADAPTATION = 250.0

# r = 지방 감소량 / 0.1 - beta * (새 적응량 / 250)^2
REWARD_FAT_SCALE = 0.1
REWARD_ADAPTATION_SCALE = 250.0
REWARD_BETA = 1.0

# 4. 비교군(Baseline) 고정 식단 설정
BASELINE_KCAL_DELTA = -450.0

# 5. 입출력 데이터 규격 (CSV 컬럼 및 저장 경로)
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

BASELINE_LOG_PATH = os.path.join(RESULTS_DIR, "baseline_log.csv")
RL_LOG_PATH = os.path.join(RESULTS_DIR, "rl_log.csv")

# 팀원 A, B가 저장하고 팀원 C가 읽어올 CSV의 필수 컬럼 순서
LOG_COLUMNS = [
    "day",           # 경과 일수 (1 ~ 90)
    "weight",        # 당일 체중 (kg)
    "lean_mass",     # 당일 제지방량 (kg)
    "bmr",           # 당일 기초대사량 (kcal)
    "tdee",          # 당일 총에너지소비량 (kcal)
    "intake_kcal",   # 당일 섭취 칼로리 (kcal)
    "action",        # 선택한 행동 번호 (0 ~ 3)
    "reward"         # 당일 획득 보상
]
