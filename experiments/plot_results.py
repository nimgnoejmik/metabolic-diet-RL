"""Compare fixed-diet and RL CSV logs using the common eight-column format.

From the repository root:
    python -m experiments.plot_results results/mock_logs

The same code can later read actual baseline_log.csv and rl_log.csv.
The mock logs are only for testing and MUST NOT be interpreted as RL results.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

# Support both "python -m experiments.plot_results" and direct script execution.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def read_log(path):
    """Read a 90-day CSV and validate the shared log format."""
    path = Path(path)
    with path.open('r', encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or list(reader.fieldnames)[:len(config.LOG_COLUMNS)] != list(config.LOG_COLUMNS):
            raise ValueError(f'{path.name}: CSV columns must start with {config.LOG_COLUMNS}')
        source_rows = list(reader)

    if len(source_rows) != config.SIMULATION_DAYS:
        raise ValueError(f'{path.name}: expected {config.SIMULATION_DAYS} days, got {len(source_rows)}')

    rows = []
    for expected_day, source in enumerate(source_rows, start=1):
        try:
            row = {key: float(source[key]) for key in config.LOG_COLUMNS}
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'{path.name}, row {expected_day}: missing/non-numeric data') from exc
        if not all(math.isfinite(number) for number in row.values()):
            raise ValueError(f'{path.name}, row {expected_day}: non-finite number')
        if row['day'] != expected_day:
            raise ValueError(f'{path.name}: day values must be 1 through {config.SIMULATION_DAYS} in order')
        if row['action'] not in config.ACTION_NAMES:
            raise ValueError(f'{path.name}, day {expected_day}: action must be an integer from 0 to {config.ACTION_DIM - 1}')
        if (row['weight'] <= 0 or row['lean_mass'] < 0 or
                row['lean_mass'] > row['weight'] or row['bmr'] <= 0 or
                row['tdee'] <= 0 or row['intake_kcal'] < 0):
            raise ValueError(f'{path.name}, day {expected_day}: invalid body or energy value')
        row['day'] = int(row['day'])
        row['action'] = int(row['action'])
        rows.append(row)
    return rows


def calculate_metrics(rows):
    """Compute metrics relative to day-zero config values (not day-one CSV)."""
    if not rows:
        raise ValueError('Cannot calculate metrics from empty data')
    last = rows[-1]
    initial_fat_mass = config.INIT_WEIGHT - config.INIT_LEAN_MASS
    final_fat_mass = last['weight'] - last['lean_mass']
    return {
        'days': len(rows),
        'final_weight': last['weight'],
        'weight_loss': config.INIT_WEIGHT - last['weight'],
        'final_lean_mass': last['lean_mass'],
        'lean_loss': config.INIT_LEAN_MASS - last['lean_mass'],
        'final_fat_mass': final_fat_mass,
        'fat_loss': initial_fat_mass - final_fat_mass,
        'final_bmr': last['bmr'],
        'bmr_change': last['bmr'] - config.INIT_BMR,
        'total_intake': sum(row['intake_kcal'] for row in rows),
        'total_reward': sum(row['reward'] for row in rows),
        'action_counts': [sum(row['action'] == action for row in rows)
                          for action in range(config.ACTION_DIM)],
    }


def plot_results(output_dir=None):
    """Read configured logs (or logs in a test folder) and save reports."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    if output_dir is None:
        # 실제 실험: config.py에서 정한 CSV 경로를 그대로 사용
        paths = {
            'baseline': PROJECT_ROOT / config.BASELINE_LOG_PATH,
            'rl': PROJECT_ROOT / config.RL_LOG_PATH,
        }
        output_dir = paths['baseline'].parent
    else:
        # 임시 실험: 지정한 폴더에 있는 같은 이름의 CSV를 사용
        output_dir = Path(output_dir)
        paths = {
            'baseline': output_dir / Path(config.BASELINE_LOG_PATH).name,
            'rl': output_dir / Path(config.RL_LOG_PATH).name,
        }
    data = {name: read_log(path) for name, path in paths.items()}
    metrics = {name: calculate_metrics(rows) for name, rows in data.items()}

    is_mock = output_dir.name == 'mock_logs'
    labels = {
        'baseline': 'Mock fixed moderate cut' if is_mock else 'Fixed diet',
        'rl': 'Mock action sequence' if is_mock else 'DQN / RL',
    }
    colors = {'baseline': '#dc2626', 'rl': '#2563eb'}

    figure = Figure(figsize=(14, 9), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 3)

    for axis, key, title, unit in [
        (axes[0, 0], 'weight', 'Body weight', 'kg'),
        (axes[0, 1], 'lean_mass', 'Lean mass', 'kg'),
        (axes[0, 2], 'bmr', 'Basal metabolic rate (BMR)', 'kcal/day'),
        (axes[1, 0], 'intake_kcal', 'Daily calorie intake', 'kcal/day'),
    ]:
        for name, rows in data.items():
            axis.plot([row['day'] for row in rows], [row[key] for row in rows],
                      color=colors[name], label=labels[name], linewidth=1.8)
        axis.set_title(title)
        axis.set_xlabel('Day')
        axis.set_ylabel(unit)
        axis.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)

    reward_axis = axes[1, 1]
    for name, rows in data.items():
        cumulative, running_total = [], 0.0
        for row in rows:
            running_total += row['reward']
            cumulative.append(running_total)
        reward_axis.plot([row['day'] for row in rows], cumulative,
                         color=colors[name], label=labels[name], linewidth=1.8)
    reward_axis.set_title('Cumulative reward')
    reward_axis.set_xlabel('Day')
    reward_axis.set_ylabel('Reward sum')
    reward_axis.grid(alpha=0.2)

    change_axis = axes[1, 2]
    names = list(data)
    positions = list(range(len(names)))
    change_axis.bar([p - 0.18 for p in positions],
                    [metrics[name]['fat_loss'] for name in names], width=0.36,
                    label='Fat loss', color='#059669')
    change_axis.bar([p + 0.18 for p in positions],
                    [metrics[name]['lean_loss'] for name in names], width=0.36,
                    label='Lean loss', color='#d97706')
    change_axis.set_xticks(positions, [labels[name] for name in names])
    change_axis.tick_params(axis='x', labelsize=8)
    change_axis.set_title('Body composition changes')
    change_axis.set_ylabel('Loss (kg; negative means gain)')
    change_axis.legend(fontsize=8)
    change_axis.grid(axis='y', alpha=0.2)

    figure.suptitle('MOCK DATA - VISUALIZATION TEST ONLY' if is_mock
                    else '90-day fixed diet vs. RL comparison', fontsize=14)
    image_path = output_dir / 'csv_comparison.png'
    figure.savefig(image_path, dpi=140, facecolor='white')
    figure.clear()

    report = {
        'data_type': 'mock - not trained DQN results' if is_mock else 'actual CSV input',
        'source_files': {name: path.name for name, path in paths.items()},
        'metrics': metrics,
    }
    metrics_path = output_dir / 'csv_metrics.json'
    metrics_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return image_path, metrics_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', nargs='?', type=Path, default=None,
                        help='Optional folder containing baseline and RL CSV logs')
    args = parser.parse_args(argv)
    if args.run_dir is not None and not args.run_dir.is_dir():
        parser.error(f'No such results folder: {args.run_dir}')
    try:
        image_path, metrics_path = plot_results(args.run_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f'Comparison graph: {image_path}')
    print(f'Metrics report: {metrics_path}')


if __name__ == '__main__':
    main()
