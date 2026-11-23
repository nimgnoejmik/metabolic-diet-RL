"""MDP v0.1 with fat-loss reward and quadratic adaptation cost."""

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
        tdee = self.bmr * config.ACTIVITY_FACTOR
        intake = self.initial_tdee * (1.0 + config.ACTION_RATIOS[action])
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
