import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.plot_results import TrainingPlotter, plot_comparison, rolling_mean
from experiments.run_rl import evaluate_policies, write_csv
from agents.diet_agent import DQNAgent


class PlotTests(unittest.TestCase):
    def test_trailing_average_handles_warmup_and_missing_loss(self):
        np.testing.assert_allclose(rolling_mean([1, 3, 5, 7], window=2), [1, 2, 4, 6])
        np.testing.assert_allclose(rolling_mean([np.nan, 2, 4], window=2),
                                   [np.nan, 2, 3], equal_nan=True)

    def test_reports_from_real_evaluation_and_partial_training(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            columns = ['episode', 'return', 'mean_loss', 'epsilon', 'fat_loss', 'lean_loss']
            write_csv(output / 'training_log.csv', [dict(zip(columns, [1, 2.5, '', 1., .2, .1]))], columns)
            plotter = TrainingPlotter(output)
            plotter.refresh()
            write_csv(output / 'training_log.csv', [dict(zip(columns, [2, 3., .25, .9, .3, .15]))], columns)
            plotter.refresh()
            plotter.finish()
            report = evaluate_policies(DQNAgent(), output, beta=1, seed=42, gamma=.99)
            (output / 'evaluation_summary.json').write_text(json.dumps(
                {'beta': 1, 'seed': 42, 'gamma': .99, 'policies': report}))
            plot_comparison(output)
            for name in ['training_curves.png', 'policy_comparison.png']:
                data = (output / name).read_bytes()
                self.assertTrue(data.startswith(b'\x89PNG\r\n\x1a\n'))
                self.assertGreater(len(data), 10000)
            self.assertFalse(list(output.glob('*.tmp.png')))


if __name__ == '__main__':
    unittest.main()
