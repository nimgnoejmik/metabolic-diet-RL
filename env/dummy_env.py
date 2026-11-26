# envs/dummy_env.py
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import config


class DummyDietEnv(gym.Env):
    """
    수정된 config.py 규격에 맞춘 팀원 B용 임시 테스트 환경.
    실제 DietEnv가 합쳐지기 전 DQN 학습 파이프라인과 CSV 출력 검증용으로 사용.
    """

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(config.ACTION_DIM)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(config.STATE_DIM,),
            dtype=np.float32,
        )
        self.current_day = 0
        self.weight = float(config.INIT_WEIGHT)
        self.lean_mass = float(config.INIT_LEAN_MASS)
        self.bmr = float(config.INIT_BMR)
        self.intake_ema = float(config.INITIAL_TDEE)
        self.state = None

    def _get_obs(self) -> np.ndarray:
        rem_days = float(max(0, config.SIMULATION_DAYS - self.current_day))
        return np.array(
            [
                self.weight,
                self.lean_mass,
                self.bmr,
                self.intake_ema,
                rem_days,
            ],
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_day = 0
        self.weight = float(config.INIT_WEIGHT)
        self.lean_mass = float(config.INIT_LEAN_MASS)
        self.bmr = float(config.INIT_BMR)
        self.intake_ema = float(config.INITIAL_TDEE)
        self.state = self._get_obs()
        return self.state, {}

    def step(self, action: int):
        action = int(action)
        self.current_day += 1

        tdee = self.bmr * config.ACTIVITY_FACTOR
        intake_kcal = max(800.0, config.INITIAL_TDEE + config.ACTION_KCAL_DELTA[action])

        # EMA 업데이트 (config.EMA_ALPHA 반영)
        self.intake_ema = (
            config.EMA_ALPHA * intake_kcal
            + (1.0 - config.EMA_ALPHA) * self.intake_ema
        )

        # 임시 상태 전이 (실제 환경 전이 수식 적용 전 파이프라인 테스트용)
        energy_balance = intake_kcal - tdee
        weight_delta = energy_balance / config.FAT_ENERGY_DENSITY
        self.weight = max(40.0, self.weight + weight_delta)

        # 감량 시 제지방 소폭 감소, 리피드(3) 시 소폭 방어/회복 모사
        if action == 0:
            self.lean_mass = max(40.0, self.lean_mass - 0.02)
        elif action == 3:
            self.lean_mass = min(self.weight, self.lean_mass + 0.01)

        # BMR 업데이트 모사
        self.bmr = max(
            1000.0,
            config.BMR_INTERCEPT + config.BMR_LEAN_COEFFICIENT * self.lean_mass
            - (0.05 if action in [0, 1] else -0.02) * config.ADAPTATION_GAIN * 100.0,
        )

        # 임시 보상 (감량 방향에 양의 보상, 극단적 행동/과도한 적자에는 일부 패널티)
        fat_loss = max(0.0, -weight_delta * config.FAT_ENERGY_FRACTION)
        reward = (fat_loss / config.REWARD_FAT_SCALE) - 0.1 * abs(config.ACTION_RATIOS[action])

        self.state = self._get_obs()
        terminated = self.current_day >= config.SIMULATION_DAYS
        truncated = False

        info = {
            "day": self.current_day,
            "weight": self.weight,
            "lean_mass": self.lean_mass,
            "bmr": self.bmr,
            "tdee": tdee,
            "intake_kcal": intake_kcal,
            "action": action,
            "reward": float(reward),
        }
        return self.state, float(reward), terminated, truncated, info