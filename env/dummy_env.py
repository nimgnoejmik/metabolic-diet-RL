# env/dummy_env.py
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import config

class DummyDietEnv(gym.Env):
    """
    팀원 B가 진짜 환경 완성 전 DQN 학습 루프를 테스트하기 위한 가짜 환경.
    규격(입력 5차원, 출력 4차원, 90일 종료)만 실제 환경과 100% 동일하게 맞춤.
    """
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(config.ACTION_DIM)
        self.observation_space = spaces.Box(
            low=0.0, high=5000.0, shape=(config.STATE_DIM,), dtype=np.float32
        )
        self.current_day = 0
        self.state = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_day = 0
        self.state = np.array([
            config.INIT_WEIGHT,
            config.INIT_LEAN_MASS,
            config.INIT_BMR,
            config.INIT_BMR * config.ACTIVITY_FACTOR,
            float(config.SIMULATION_DAYS)
        ], dtype=np.float32)
        return self.state, {}

    def step(self, action):
        self.current_day += 1
        
        # 임시로 임의의 변화량 적용 (학습 코드가 굴러가는지 테스트용)
        weight, lean_mass, bmr, avg_kcal, rem_days = self.state
        
        # 행동에 따라 체중이 조금씩 변하는 척 모사
        weight_change = -0.05 if action in [0, 1] else 0.02
        weight = max(40.0, weight + weight_change)
        rem_days = float(config.SIMULATION_DAYS - self.current_day)
        
        self.state = np.array([weight, lean_mass, bmr, avg_kcal, rem_days], dtype=np.float32)
        
        # 임시 보상 (감량 행동 시 플러스 점수)
        reward = 1.0 if action in [0, 1] else -0.2
        terminated = (self.current_day >= config.SIMULATION_DAYS)
        truncated = False
        
        info = {
            "day": self.current_day,
            "weight": weight,
            "lean_mass": lean_mass,
            "bmr": bmr,
            "tdee": bmr * config.ACTIVITY_FACTOR,
            "intake_kcal": 2000.0,
            "action": action,
            "reward": reward
        }
        return self.state, float(reward), terminated, truncated, info
