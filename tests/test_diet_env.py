import unittest
import numpy as np
from gymnasium.utils.env_checker import check_env
import gymnasium as gym
import config
from env.diet_env import DietEnv


class DietEnvTests(unittest.TestCase):
    def test_api(self):
        check_env(DietEnv(), skip_render_check=True)

    def test_first_day_equations(self):
        env = DietEnv()
        obs, _ = env.reset(seed=42)
        np.testing.assert_allclose(obs, [80, 60, 1666, 2332.4, 90])
        obs, reward, done, truncated, info = env.step(1)
        # Independent one-day hand calculation: 20% deficit = 466.48 kcal.
        self.assertAlmostEqual(info['intake_kcal'], 1865.92)
        self.assertAlmostEqual(info['fat_mass'], 20 - 419.832 / 7700)
        self.assertAlmostEqual(info['lean_mass'], 60 - 46.648 / 1800)
        self.assertAlmostEqual(info['ema_intake'], 2265.76)
        self.assertAlmostEqual(info['adaptation'], 0.6664)
        self.assertAlmostEqual(info['bmr'], 1664.773824)
        self.assertAlmostEqual(reward, (419.832 / 7700) / 0.1 - (0.6664 / 250) ** 2)
        self.assertEqual((done, truncated), (False, False))
        self.assertEqual(reward, info['reward'])
        self.assertTrue(set(config.LOG_COLUMNS).issubset(info))

    def test_reward_beta_changes_reward_not_transition(self):
        envs = [DietEnv(reward_beta=b) for b in (0, 1, 3)]
        for env in envs:
            env.reset()
        for _ in range(90):
            results = [env.step(0) for env in envs]
            for result in results[1:]:
                np.testing.assert_array_equal(result[0], results[0][0])
            cost = (results[0][4]['adaptation'] / 250) ** 2
            self.assertAlmostEqual(results[0][1] - results[2][1], 3 * cost)
        for beta in [-1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                DietEnv(reward_beta=beta)
        env = DietEnv(reward_beta=0)
        env.reset()
        self.assertLess(env.step(3)[1], 0)

    def test_90_days_all_actions(self):
        for action in range(4):
            env = DietEnv()
            env.reset(seed=42)
            intake = None
            for day in range(1, 91):
                obs, _, done, truncated, info = env.step(action)
                self.assertEqual(done, day == 90)
                self.assertFalse(truncated)
                self.assertTrue(env.observation_space.contains(obs))
                self.assertGreater(info['fat_mass'], 0)
                self.assertGreater(info['lean_mass'], 0)
                self.assertAlmostEqual(info['weight'], info['fat_mass'] + info['lean_mass'])
                self.assertGreaterEqual(info['adaptation'], 0)
                self.assertLessEqual(info['adaptation'], 250)
                if intake is not None:
                    self.assertEqual(intake, info['intake_kcal'])
                intake = info['intake_kcal']
            self.assertEqual(obs[-1], 0)
            with self.assertRaises(gym.error.ResetNeeded):
                env.step(action)

    def test_maintenance_and_ablation(self):
        env = DietEnv()
        initial, _ = env.reset()
        for _ in range(90):
            obs, *_ = env.step(2)
        np.testing.assert_allclose(obs[:4], initial[:4])
        env = DietEnv(adaptation_enabled=False)
        env.reset()
        for _ in range(90):
            _, _, _, _, info = env.step(0)
            self.assertEqual(info['adaptation'], 0)
        self.assertLess(info['bmr'], config.INIT_BMR)

    def test_recovery_and_reset(self):
        env = DietEnv()
        original, _ = env.reset(seed=42)
        for _ in range(30):
            env.step(0)
        before = env.adaptation
        for _ in range(30):
            env.step(3)
        self.assertLess(env.adaptation, before)
        reset, _ = env.reset(seed=42)
        np.testing.assert_array_equal(reset, original)
        self.assertEqual(env.adaptation, 0)

    def test_invalid_action_and_observation_ownership(self):
        env = DietEnv()
        with self.assertRaises(gym.error.ResetNeeded):
            env.step(0)
        obs, _ = env.reset()
        for action in [-1, 4, 0.5, True]:
            with self.assertRaises(ValueError):
                env.step(action)
        self.assertEqual(env.current_day, 0)
        obs[:] = 0
        self.assertEqual(env.weight, 80)


if __name__ == '__main__':
    unittest.main()
