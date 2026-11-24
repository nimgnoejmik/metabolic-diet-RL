import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import config
from env.diet_env import DietEnv, FixedDietEnv
from experiments.run_baseline import run_baseline
from experiments.plot_results import read_log, calculate_metrics


class BaselineTests(unittest.TestCase):
    def test_gym_api(self):
        check_env(FixedDietEnv(), skip_render_check=True)

    def test_first_day_equations(self):
        env = FixedDietEnv()
        env.reset(seed=config.SEED)
        _, reward, done, truncated, info = env.step(1)
        self.assertAlmostEqual(info['intake_kcal'], 1882.4)
        self.assertAlmostEqual(info['fat_mass'], 20 - 405 / 7700)
        self.assertAlmostEqual(info['lean_mass'], 59.975)
        self.assertAlmostEqual(info['adaptation'], 0.05 * 0.2 * 450 / 7)
        self.assertAlmostEqual(info['bmr'], 1666 - 0.54 - 0.05 * 0.2 * 450 / 7)
        self.assertAlmostEqual(reward, (405 / 7700) / 0.1 - (info['adaptation'] / 250) ** 2)
        self.assertFalse(done or truncated)

    def test_fixed_intake_and_lifecycle(self):
        env = FixedDietEnv()
        with self.assertRaises(gym.error.ResetNeeded):
            env.step(1)
        env.reset()
        for action in [0, 2, 3, True, 1.5]:
            with self.assertRaises(ValueError):
                env.step(action)
        for day in range(1, 91):
            obs, _, done, truncated, info = env.step(1)
            self.assertAlmostEqual(info['intake_kcal'], 1882.4)
            self.assertEqual(info['action'], 1)
            self.assertEqual(done, day == 90)
            self.assertFalse(truncated)
            self.assertTrue(env.observation_space.contains(obs))
        self.assertLess(info['tdee'], env.initial_tdee)
        with self.assertRaises(gym.error.ResetNeeded):
            env.step(1)
        env.reset()
        self.assertEqual(env.current_day, 0)

    def test_identical_dynamics_at_identical_intake(self):
        with patch.object(config, 'BASELINE_KCAL_DELTA', config.INITIAL_TDEE * config.ACTION_RATIOS[1]):
            baseline, rl = FixedDietEnv(), DietEnv()
            baseline.reset()
            rl.reset()
            for _ in range(config.SIMULATION_DAYS):
                left, right = baseline.step(1), rl.step(1)
                np.testing.assert_allclose(left[0], right[0])
                self.assertAlmostEqual(left[1], right[1])

    def test_csv_metadata_and_plot_compatibility(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'baseline.csv'
            path, metadata_path = run_baseline(target)
            with path.open(newline='', encoding='utf-8') as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, config.LOG_COLUMNS)
                rows = list(reader)
            self.assertEqual([int(row['day']) for row in rows], list(range(1, 91)))
            self.assertTrue(all(int(row['action']) == 1 for row in rows))
            data = json.loads(metadata_path.read_text())
            self.assertAlmostEqual(data['intake_kcal'], 1882.4)
            self.assertAlmostEqual(data['summary']['total_intake'], 169416)
            calculate_metrics(read_log(path))
            original = path.read_bytes()
            with self.assertRaises(FileExistsError):
                run_baseline(target)
            self.assertEqual(path.read_bytes(), original)
            run_baseline(target, overwrite=True)
            self.assertEqual(path.read_bytes(), original)

    def test_default_path_and_ablation(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'configured.csv'
            with patch.object(config, 'BASELINE_LOG_PATH', str(target)):
                path, metadata = run_baseline(adaptation_enabled=False, reward_beta=0)
            self.assertEqual(path, target)
            data = json.loads(metadata.read_text())
            self.assertEqual(data['summary']['final_adaptation'], 0)
            self.assertEqual(data['reward_beta'], 0)
            with self.assertRaises(ValueError):
                run_baseline(Path(directory) / 'bad.json')


if __name__ == '__main__':
    unittest.main()
