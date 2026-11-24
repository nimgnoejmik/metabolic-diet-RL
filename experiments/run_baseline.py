"""팀원 A: 고정 칼로리 식단 90일 실행 및 공통 CSV 저장."""
import argparse
import csv
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from env.diet_env import FixedDietEnv


def run_baseline(output_path=None, *, seed=config.SEED, reward_beta=config.REWARD_BETA,
                 adaptation_enabled=True, overwrite=False):
    """CSV와 설정 JSON 저장. 기본값은 config.BASELINE_LOG_PATH이며 기존 파일은 보호."""
    path = Path(config.BASELINE_LOG_PATH if output_path is None else output_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if path.suffix.lower() != '.csv':
        raise ValueError('Output must have a .csv extension')
    metadata_path = path.with_suffix('.json')
    if not overwrite and (path.exists() or metadata_path.exists()):
        raise FileExistsError(f'Result already exists: {path}. Use --overwrite or another --output.')
    env = FixedDietEnv(reward_beta=reward_beta, adaptation_enabled=adaptation_enabled)
    try:
        _, initial = env.reset(seed=seed)
        rows = []
        for _ in range(config.SIMULATION_DAYS):
            _, _, terminated, truncated, info = env.step(1)
            rows.append({key: info[key] for key in config.LOG_COLUMNS})
            if terminated or truncated:
                break
        if len(rows) != config.SIMULATION_DAYS or not terminated or truncated:
            raise RuntimeError('Baseline did not complete the configured horizon')
        metadata = {
            'policy': 'fixed_baseline', 'seed': seed, 'days': len(rows),
            'initial_tdee': env.initial_tdee, 'intake_kcal': env.fixed_intake,
            'baseline_kcal_delta': config.BASELINE_KCAL_DELTA,
            'csv_action': 1,
            'action_meaning': 'Fixed baseline identifier; NOT the RL action-1 intake mapping',
            'reward_beta': reward_beta, 'adaptation_enabled': adaptation_enabled,
            'config': {key: value for key, value in vars(config).items() if key.isupper()},
            'summary': {
                'final_weight': info['weight'], 'final_lean_mass': info['lean_mass'],
                'fat_loss': initial['fat_mass'] - info['fat_mass'],
                'final_bmr': info['bmr'], 'final_adaptation': info['adaptation'],
                'total_reward': sum(row['reward'] for row in rows),
                'total_intake': sum(row['intake_kcal'] for row in rows),
            },
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w' if overwrite else 'x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=config.LOG_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        with metadata_path.open('w' if overwrite else 'x', encoding='utf-8') as stream:
            json.dump(metadata, stream, ensure_ascii=False, indent=2)
        return path, metadata_path
    finally:
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--seed', type=int, default=config.SEED)
    parser.add_argument('--beta', type=float, default=config.REWARD_BETA)
    parser.add_argument('--no-adaptation', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    try:
        path, metadata = run_baseline(args.output, seed=args.seed, reward_beta=args.beta,
                                      adaptation_enabled=not args.no_adaptation,
                                      overwrite=args.overwrite)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f'Baseline CSV: {path}')
    print(f'Baseline settings: {metadata}')


if __name__ == '__main__':
    main()
