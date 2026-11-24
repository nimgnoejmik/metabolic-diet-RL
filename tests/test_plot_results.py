"""Tests for C's mock CSV generation, metrics, and visualization.

Run from the repository root:
    python -m unittest discover -s tests -v
"""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import config
from experiments.generate_mock_logs import generate_rows, write_csv
from experiments.plot_results import calculate_metrics, plot_results, read_log


class TestCVisualization(unittest.TestCase):
    def test_mock_csv_has_90_days_and_correct_columns(self):
        """The generator follows the team's common eight-column CSV format."""
        with TemporaryDirectory() as directory:
            csv_path = Path(directory) / 'baseline_log.csv'
            write_csv(csv_path, generate_rows('baseline'))
            with csv_path.open(encoding='utf-8', newline='') as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, config.LOG_COLUMNS)
                saved_rows = list(reader)
            self.assertEqual(len(saved_rows), config.SIMULATION_DAYS)
            self.assertEqual(saved_rows[0]['day'], '1')
            self.assertEqual(saved_rows[-1]['day'], str(config.SIMULATION_DAYS))

    def test_metrics_calculation_matches_input(self):
        """Metrics are computed from CSV and day-zero values, not guessed."""
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'rl_log.csv'
            original_rows = generate_rows('rl')
            write_csv(path, original_rows)
            rows = read_log(path)
            result = calculate_metrics(rows)

            self.assertEqual(result['days'], config.SIMULATION_DAYS)
            self.assertAlmostEqual(result['weight_loss'], config.INIT_WEIGHT - rows[-1]['weight'])
            self.assertAlmostEqual(result['lean_loss'], config.INIT_LEAN_MASS - rows[-1]['lean_mass'])
            self.assertAlmostEqual(result['bmr_change'], rows[-1]['bmr'] - config.INIT_BMR)
            self.assertAlmostEqual(result['total_intake'], sum(row['intake_kcal'] for row in rows))
            self.assertAlmostEqual(result['total_reward'], sum(row['reward'] for row in rows))
            self.assertEqual(sum(result['action_counts']), config.SIMULATION_DAYS)

    def test_plot_and_json_are_created_from_mock_csv(self):
        """Both reports are produced using CSV files alone, without B's code."""
        with TemporaryDirectory() as directory:
            output = Path(directory) / 'mock_logs'
            output.mkdir()
            write_csv(output / 'baseline_log.csv', generate_rows('baseline'))
            write_csv(output / 'rl_log.csv', generate_rows('rl'))

            png, metrics_file = plot_results(output)
            self.assertTrue(png.is_file())
            self.assertTrue(metrics_file.is_file())
            self.assertEqual(png.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
            result = json.loads(metrics_file.read_text(encoding='utf-8'))
            self.assertEqual(result['data_type'], 'mock - not trained DQN results')
            self.assertIn('baseline', result['metrics'])
            self.assertIn('rl', result['metrics'])

    def test_invalid_action_is_rejected(self):
        """Action identifiers must be in the agreed range 0..3."""
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'bad_log.csv'
            rows = generate_rows('baseline')
            rows[0]['action'] = config.ACTION_DIM  # An invalid action ID
            write_csv(path, rows)
            with self.assertRaisesRegex(ValueError, 'action'):
                read_log(path)

    def test_missing_day_is_rejected(self):
        """A partial CSV must not be mislabeled as a full 90-day run."""
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'short_log.csv'
            write_csv(path, generate_rows('baseline')[:-1])
            with self.assertRaisesRegex(ValueError, 'expected'):
                read_log(path)


if __name__ == '__main__':
    unittest.main()
