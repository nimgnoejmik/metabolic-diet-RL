"""Generate sample 90-day CSV logs for visualization tests only.

These files are NOT results from DietEnv or a trained RL agent.
From the repository root:
    python -m experiments.generate_mock_logs
"""

import csv
import random
from pathlib import Path
import sys

# Allow both `python -m experiments.generate_mock_logs` and direct execution.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def generate_rows(policy):
    """Create illustrative rows following config.LOG_COLUMNS exactly."""
    if policy not in ('baseline', 'rl'):
        raise ValueError(f'Unknown mock policy: {policy}')

    rng = random.Random(config.SEED)
    weight = float(config.INIT_WEIGHT)
    lean_mass = float(config.INIT_LEAN_MASS)
    bmr = float(config.INIT_BMR)
    initial_tdee = config.INIT_BMR * config.ACTIVITY_FACTOR
    rows = []

    for day in range(1, config.SIMULATION_DAYS + 1):
        # This is a *mock* fixed moderate-cut action, not the official
        # -450 kcal baseline; that baseline is implemented by team A.
        action = 1 if policy == 'baseline' else rng.randrange(config.ACTION_DIM)
        intake_kcal = initial_tdee + config.ACTION_KCAL_DELTA[action]
        tdee = bmr * config.ACTIVITY_FACTOR

        # Synthetic changes solely to exercise plotting and metrics code.
        # These are not the team's physiology model or validated reward.
        weight_change = (intake_kcal - tdee) / 7700.0
        lean_change = weight_change * 0.15
        weight += weight_change
        lean_mass += lean_change
        bmr = config.INIT_BMR + (lean_mass - config.INIT_LEAN_MASS) * 20.0
        reward = -weight_change * 10.0

        row = {
            'day': day,
            'weight': round(weight, 5),
            'lean_mass': round(lean_mass, 5),
            'bmr': round(bmr, 5),
            'tdee': round(tdee, 5),
            'intake_kcal': round(intake_kcal, 5),
            'action': action,
            'reward': round(reward, 6),
        }
        rows.append(row)

    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=config.LOG_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    output_dir = PROJECT_ROOT / config.RESULTS_DIR / 'mock_logs'
    for policy, filename in (
        ('baseline', Path(config.BASELINE_LOG_PATH).name),
        ('rl', Path(config.RL_LOG_PATH).name),
    ):
        path = output_dir / filename
        rows = generate_rows(policy)
        write_csv(path, rows)
        print(f'Created {path} ({len(rows)} rows, MOCK DATA)')
    print('For visualization tests only; NOT trained DQN or final baseline results.')


if __name__ == '__main__':
    main()
