"""팀원 A: MDP v0.1 식단 환경.

관측: [체중(kg), 제지방량(kg), BMR(kcal/day), 섭취 EMA(kcal/day), 남은 일수].
행동: 초기 TDEE의 70%, 80%, 100%, 110% 섭취. 하루를 한 스텝으로 계산한다.
순서: 당일 TDEE/에너지 수지 → 체성분 → EMA → 적응량 → 다음 날 BMR.
보상: 지방 감소량 / 0.1 - beta * (다음 적응량 / 250)^2.

사용 예:
    env = DietEnv()
    obs, info = env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(1)

info의 tdee는 당일 시작 소비량, 신체 지표는 당일 종료 상태다.
next_tdee는 다음 날 소비량이며, CSV에는 config.LOG_COLUMNS만 선택한다.
90일째 terminated=True가 되면 다음 step 전에 reset해야 한다.
추가 대사 적응만 끄려면 adaptation_enabled=False를 사용한다.

고정 에너지 분배 가정 때문에 제지방 변화는 지방 변화에 비례한다.
계수는 실험용 가정이며 개인의 실제 신체 변화를 예측하는 모델이 아니다.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np

import config


class DietEnv(gym.Env):
    """One day per step; fixed initial subject and 90-day finite horizon.

    Observation: weight, lean mass, BMR, intake EMA, remaining days.
    Coefficients are experimental assumptions, not a validated physiology model.
    """

    metadata = {"render_modes": []}

    def __init__(self, *, adaptation_enabled=True, reward_beta=config.REWARD_BETA):
        super().__init__()
        if not np.isfinite(reward_beta) or reward_beta < 0:
            raise ValueError("reward_beta must be finite and nonnegative")
        self.reward_beta = float(reward_beta)
        self.adaptation_enabled = bool(adaptation_enabled)
        self.action_space = spaces.Discrete(config.ACTION_DIM)
        self.observation_space = spaces.Box(
            low=np.zeros(config.STATE_DIM, dtype=np.float32),
            high=np.array([500, 500, 20000, 20000, config.SIMULATION_DAYS], dtype=np.float32),
            dtype=np.float32,
        )
        self._ready = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.current_day = 0
        self.weight = float(config.INIT_WEIGHT)
        self.lean_mass = float(config.INIT_LEAN_MASS)
        self.fat_mass = self.weight - self.lean_mass
        self.adaptation = 0.0
        self.bmr = config.BMR_INTERCEPT + config.BMR_LEAN_COEFFICIENT * self.lean_mass
        self.initial_tdee = self.bmr * config.ACTIVITY_FACTOR
        self.ema_intake = self.initial_tdee
        self._ready = True
        return self._get_obs(), self._get_info()

    def _get_obs(self):
        return np.array([
            self.weight, self.lean_mass, self.bmr, self.ema_intake,
            config.SIMULATION_DAYS - self.current_day,
        ], dtype=np.float32)

    def _get_info(self):
        return {
            "day": self.current_day, "weight": self.weight,
            "lean_mass": self.lean_mass, "bmr": self.bmr,
            "fat_mass": self.fat_mass, "adaptation": self.adaptation,
            "ema_intake": self.ema_intake,
            "next_tdee": self.bmr * config.ACTIVITY_FACTOR,
            "reward_beta": self.reward_beta,
        }

    def step(self, action):
        if not self._ready:
            raise gym.error.ResetNeeded("Call reset() before step() or after episode end.")
        if isinstance(action, (bool, np.bool_)) or not self.action_space.contains(action):
            raise ValueError("action must be an integer in {0, 1, 2, 3}")
        action = int(action)
        intake = self.initial_tdee * (1.0 + config.ACTION_RATIOS[action])
        return self._step_with_intake(intake, action)

    def _step_with_intake(self, intake, action):
        """RL과 고정 식단이 공유하는 하루 상태 전이·보상 계산."""
        if not self._ready:
            raise gym.error.ResetNeeded("Call reset() before step() or after episode end.")
        if not np.isfinite(intake) or intake < 0:
            raise ValueError("intake must be finite and nonnegative")
        tdee = self.bmr * config.ACTIVITY_FACTOR
        balance = intake - tdee
        fat_mass = self.fat_mass + config.FAT_ENERGY_FRACTION * balance / config.FAT_ENERGY_DENSITY
        lean_mass = self.lean_mass + (1.0 - config.FAT_ENERGY_FRACTION) * balance / config.LEAN_ENERGY_DENSITY
        ema = (1.0 - config.EMA_ALPHA) * self.ema_intake + config.EMA_ALPHA * intake
        target = float(np.clip(config.ADAPTATION_GAIN * max(0.0, tdee - ema), 0.0, config.MAX_ADAPTATION))
        rate = (config.ADAPTATION_INCREASE_RATE if target > self.adaptation
                else config.ADAPTATION_RECOVERY_RATE)
        adaptation = (float(np.clip(self.adaptation + rate * (target - self.adaptation),
                                    0.0, config.MAX_ADAPTATION))
                      if self.adaptation_enabled else 0.0)
        bmr = config.BMR_INTERCEPT + config.BMR_LEAN_COEFFICIENT * lean_mass - adaptation
        if not np.all(np.isfinite([fat_mass, lean_mass, bmr, ema])) or min(fat_mass, lean_mass, bmr) <= 0:
            raise ValueError("Transition outside model domain; review model parameters.")
        fat_reward = (self.fat_mass - fat_mass) / config.REWARD_FAT_SCALE
        adaptation_penalty = self.reward_beta * (adaptation / config.REWARD_ADAPTATION_SCALE) ** 2
        reward = float(fat_reward - adaptation_penalty)
        self.fat_mass, self.lean_mass = fat_mass, lean_mass
        self.weight = fat_mass + lean_mass
        self.ema_intake, self.adaptation, self.bmr = ema, adaptation, bmr
        self.current_day += 1
        terminated = self.current_day >= config.SIMULATION_DAYS
        self._ready = not terminated
        info = self._get_info()
        info.update(tdee=tdee, intake_kcal=intake, action=action, reward=reward,
                    fat_reward=float(fat_reward), adaptation_penalty=float(adaptation_penalty),
                    energy_balance=balance, adaptation_target=target)
        return self._get_obs(), reward, terminated, False, info


class FixedDietEnv(DietEnv):
    """초기 TDEE + BASELINE_KCAL_DELTA를 에피소드 전체에 적용하는 비교군.

    step(1)의 1은 비교군 내 일반 감량 식단 식별자다. RL DietEnv의
    행동 1(초기 TDEE의 80%)과 섭취량이 다르다. CSV action 범위 0~3을
    유지하며 실제 칼로리는 intake_kcal와 실행 설정을 기준으로 해석한다.
    """

    def __init__(self, *, adaptation_enabled=True, reward_beta=config.REWARD_BETA):
        super().__init__(adaptation_enabled=adaptation_enabled, reward_beta=reward_beta)
        self.action_space = spaces.Discrete(1, start=1)

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.fixed_intake = self.initial_tdee + config.BASELINE_KCAL_DELTA
        if not np.isfinite(self.fixed_intake) or self.fixed_intake < 0:
            self._ready = False
            raise ValueError("Initial TDEE + BASELINE_KCAL_DELTA must be nonnegative and finite")
        info.update(policy="fixed_baseline", fixed_intake_kcal=float(self.fixed_intake))
        return obs, info

    def step(self, action):
        if not self._ready:
            raise gym.error.ResetNeeded("Call reset() before step() or after episode end.")
        if isinstance(action, (bool, np.bool_)) or not self.action_space.contains(action):
            raise ValueError("FixedDietEnv only accepts action 1 (fixed baseline)")
        obs, reward, terminated, truncated, info = self._step_with_intake(self.fixed_intake, 1)
        info.update(policy="fixed_baseline", fixed_intake_kcal=float(self.fixed_intake))
        return obs, reward, terminated, truncated, info
