"""단일 DQN reward_beta 스윕 평가·시각화 동작 테스트."""

import json
from pathlib import Path
import tempfile
import unittest

from experiments.eval_double_dqn_comparison import run_three_way_eval
from experiments.eval_reward_beta import run_reward_beta_eval
from experiments.plot_results import read_log


class RewardBetaEvalTests(unittest.TestCase):
    def test_sweep_generates_valid_logs_summary_and_plot(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            image_path, summary_path = run_reward_beta_eval(
                betas=(0.0, 1.0), episodes=2, output_dir=out_dir
            )

            self.assertTrue(image_path.is_file())
            self.assertGreater(image_path.stat().st_size, 0)
            self.assertTrue(summary_path.is_file())

            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["betas"], [0.0, 1.0])
            self.assertEqual(len(summary["results"]), 2)

            for tag in ("beta_0", "beta_1"):
                rl_rows = read_log(out_dir / tag / "rl_log.csv")
                base_rows = read_log(out_dir / tag / "baseline_log.csv")
                self.assertEqual(len(rl_rows), 90)
                self.assertEqual(len(base_rows), 90)

            # Reuse existing CSVs + train Double DQN, then verify plot-only mode
            three_img, three_json = run_three_way_eval(
                betas=(1.0,), episodes=2, output_dir=out_dir
            )
            self.assertTrue(three_img.is_file())
            self.assertTrue(three_json.is_file())
            self.assertEqual(len(read_log(out_dir / "beta_1" / "double_dqn_log.csv")), 90)

            three_img2, three_json2 = run_three_way_eval(
                betas=(1.0,), episodes=2, output_dir=out_dir, plot_only=True
            )
            self.assertEqual(three_img, three_img2)
            self.assertEqual(three_json, three_json2)

    def test_agents_use_stabilized_defaults(self):
        import numpy as np
        import torch.nn as nn
        import config
        from agents.diet_agent import DietAgent
        from agents.doubleDQN_agent import DoubleDQNAgent

        init_state = np.array(
            [
                config.INIT_WEIGHT,
                config.INIT_LEAN_MASS,
                config.INIT_BMR,
                config.INITIAL_TDEE,
                float(config.SIMULATION_DAYS),
            ],
            dtype=np.float32,
        )
        for cls in (DietAgent, DoubleDQNAgent):
            agent = cls(state_dim=config.STATE_DIM, action_dim=config.ACTION_DIM)
            self.assertEqual(agent.target_sync_freq, 200)
            self.assertIsInstance(agent.loss_fn, nn.SmoothL1Loss)
            np.testing.assert_allclose(agent._normalize_state(init_state), np.ones(5, dtype=np.float32))

        soft_agent = DoubleDQNAgent(state_dim=config.STATE_DIM, action_dim=config.ACTION_DIM, tau=0.005)
        self.assertEqual(soft_agent.tau, 0.005)


if __name__ == "__main__":
    unittest.main()
