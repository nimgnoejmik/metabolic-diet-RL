"""Train DQN, then evaluate greedy DQN and fixed/random policies."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import sys
import time

# Support both `python -m experiments.run_rl` and direct script invocation.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gymnasium
import numpy as np
import torch

import config
from agents.diet_agent import DQNAgent, DQNSettings
from env.diet_env import DietEnv
from experiments.plot_results import TrainingPlotter, plot_comparison


DIAGNOSTIC_COLUMNS = config.LOG_COLUMNS + [
    'fat_mass', 'adaptation', 'ema_intake', 'next_tdee', 'energy_balance',
    'adaptation_target', 'fat_reward', 'adaptation_penalty',
]


def write_csv(path, rows, columns):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def evaluate(policy, *, beta, seed, gamma):
    """Fresh environment; no replay insertion, exploration or gradient updates."""
    env = DietEnv(reward_beta=beta)
    obs, initial = env.reset(seed=seed)
    rows = []
    while True:
        action = int(policy(obs))
        obs, _, terminated, truncated, info = env.step(action)
        rows.append(info)
        if terminated or truncated:
            break
    last = rows[-1]
    summary = {
        'return': sum(r['reward'] for r in rows),
        'discounted_return': sum(gamma ** t * r['reward'] for t, r in enumerate(rows)),
        'final_weight': last['weight'], 'final_fat_mass': last['fat_mass'],
        'fat_loss': initial['fat_mass'] - last['fat_mass'],
        'final_lean_mass': last['lean_mass'], 'lean_loss': initial['lean_mass'] - last['lean_mass'],
        'final_bmr': last['bmr'], 'final_adaptation': last['adaptation'],
        'mean_adaptation': float(np.mean([r['adaptation'] for r in rows])),
        'total_intake': sum(r['intake_kcal'] for r in rows),
        'action_counts': [sum(r['action'] == a for r in rows) for a in range(config.ACTION_DIM)],
    }
    env.close()
    return rows, summary


def evaluate_policies(agent, output, *, beta, seed, gamma):
    rng = np.random.default_rng(seed)
    policies = {'dqn': lambda obs: agent.select_action(obs, explore=False)}
    policies.update({f'fixed_{a}': (lambda obs, action=a: action) for a in range(config.ACTION_DIM)})
    policies['random'] = lambda obs: int(rng.integers(config.ACTION_DIM))
    summaries = {}
    for name, policy in policies.items():
        rows, summaries[name] = evaluate(policy, beta=beta, seed=seed, gamma=gamma)
        write_csv(output / f'{name}_diagnostics.csv', rows, DIAGNOSTIC_COLUMNS)
        if name == 'dqn':
            write_csv(output / 'rl_log.csv', rows, config.LOG_COLUMNS)
        elif name == f'fixed_{config.BASELINE_ACTION}':
            write_csv(output / 'baseline_log.csv', rows, config.LOG_COLUMNS)
    return summaries


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def nonnegative_int(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError('must be nonnegative')
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=positive_int, default=config.DQN_EPISODES)
    parser.add_argument('--beta', type=float, default=config.REWARD_BETA)
    parser.add_argument('--seed', type=nonnegative_int, default=config.SEED)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'mps'], default='cpu')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--eval-only', type=Path, help='Evaluate a saved snapshot without training')
    parser.add_argument('--save-every', type=positive_int, default=100)
    parser.add_argument('--log-every', type=positive_int, default=50)
    parser.add_argument('--plot-every', type=positive_int, default=50, help='Graph and greedy evaluation interval (episodes)')
    parser.add_argument('--live-plot', action='store_true', help='Show an updating graph window; close it when done')
    parser.add_argument('--no-plots', action='store_true', help='Disable graph generation and periodic evaluation')
    parser.add_argument('--torch-threads', type=positive_int, default=1)
    parser.add_argument('--learning-rate', type=float, default=config.DQN_LEARNING_RATE)
    parser.add_argument('--gamma', type=float, default=config.DQN_GAMMA)
    parser.add_argument('--batch-size', type=positive_int, default=config.DQN_BATCH_SIZE)
    parser.add_argument('--buffer-size', type=positive_int, default=config.DQN_BUFFER_SIZE)
    parser.add_argument('--learning-starts', type=nonnegative_int, default=config.DQN_LEARNING_STARTS)
    parser.add_argument('--train-frequency', type=positive_int, default=config.DQN_TRAIN_FREQUENCY)
    parser.add_argument('--target-update-interval', type=positive_int, default=config.DQN_TARGET_UPDATE_INTERVAL)
    parser.add_argument('--epsilon-decay-steps', type=positive_int, default=config.DQN_EPSILON_DECAY_STEPS)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not np.isfinite(args.beta) or args.beta < 0:
        raise ValueError('beta must be finite and nonnegative')
    torch.set_num_threads(args.torch_threads)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable; use --device cpu')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('MPS is unavailable; use --device cpu')
    settings = DQNSettings(
        learning_rate=args.learning_rate, gamma=args.gamma, batch_size=args.batch_size,
        buffer_size=args.buffer_size, learning_starts=args.learning_starts,
        train_frequency=args.train_frequency, target_update_interval=args.target_update_interval,
        epsilon_decay_steps=args.epsilon_decay_steps,
    )
    if args.eval_only:
        agent, saved = DQNAgent.load(args.eval_only, device=args.device)
        current_environment = {k: v for k, v in vars(config).items() if k.isupper()}
        if saved.get('environment') != current_environment:
            # Output paths may change on a different machine; model constants may not.
            old = {k: v for k, v in saved.get('environment', {}).items()
                   if not k.endswith('_PATH') and k != 'RESULTS_DIR' and not k.startswith('DQN_')}
            current = {k: v for k, v in current_environment.items()
                       if not k.endswith('_PATH') and k != 'RESULTS_DIR' and not k.startswith('DQN_')}
            # JSON snapshots convert integer dictionary keys to strings only in run_config.json;
            # torch snapshots retain the original dictionary key types.
            if old != current:
                raise ValueError('Environment config differs from the saved model; restore its config first')
        beta, seed, settings = saved['beta'], saved['seed'], agent.settings
        print(f'Evaluation uses snapshot beta={beta}, seed={seed}, gamma={settings.gamma}', flush=True)
    else:
        agent = DQNAgent(settings, seed=args.seed, device=args.device)
        beta, seed = args.beta, args.seed
    mode = 'eval' if args.eval_only else 'dqn'
    output = args.output_dir or Path(config.RESULTS_DIR) / (
        f'{mode}_beta{beta:g}_seed{seed}_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {output}')
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        'beta': beta, 'seed': seed, 'settings': asdict(settings),
        'environment': {k: v for k, v in vars(config).items() if k.isupper()},
        'versions': {'python': sys.version.split()[0], 'torch': str(torch.__version__),
                     'numpy': np.__version__, 'gymnasium': gymnasium.__version__},
        'device': args.device, 'requested_episodes': args.episodes if not args.eval_only else 0,
        'eval_only_source': str(args.eval_only) if args.eval_only else None,
    }
    (output / 'run_config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Results: {output}', flush=True)
    plotter = TrainingPlotter(output, live=args.live_plot) if not args.no_plots and not args.eval_only else None
    if plotter:
        write_csv(output / 'evaluation_log.csv', [], ['episode', 'return', 'discounted_return', 'fat_loss', 'lean_loss', 'final_adaptation'])
    started = time.perf_counter()
    if not args.eval_only:
        env = DietEnv(reward_beta=beta)
        columns = ['episode', 'steps', 'updates', 'epsilon', 'return', 'discounted_return',
                   'mean_loss', 'fat_loss', 'lean_loss', 'final_adaptation']
        with (output / 'training_log.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for episode in range(1, args.episodes + 1):
                obs, initial = env.reset(seed=seed + episode - 1)
                total = discounted = 0.0
                losses = []
                day = 0
                while True:
                    action = agent.select_action(obs)
                    next_obs, reward, terminated, truncated, info = env.step(action)
                    agent.observe(obs, action, reward, next_obs, terminated)
                    loss = agent.learn()
                    if loss is not None:
                        losses.append(loss)
                    total += reward
                    discounted += settings.gamma ** day * reward
                    obs = next_obs
                    day += 1
                    if terminated or truncated:
                        break
                writer.writerow({
                    'episode': episode, 'steps': agent.env_steps, 'updates': agent.updates,
                    'epsilon': agent.epsilon, 'return': total, 'discounted_return': discounted,
                    'mean_loss': float(np.mean(losses)) if losses else '',
                    'fat_loss': initial['fat_mass'] - info['fat_mass'],
                    'lean_loss': initial['lean_mass'] - info['lean_mass'],
                    'final_adaptation': info['adaptation'],
                })
                stream.flush()
                if plotter:
                    if episode == 1 or episode % args.plot_every == 0 or episode == args.episodes:
                        _, evaluation = evaluate(lambda obs: agent.select_action(obs, explore=False),
                                                 beta=beta, seed=seed, gamma=settings.gamma)
                        with (output / 'evaluation_log.csv').open('a', encoding='utf-8', newline='') as eval_stream:
                            eval_writer = csv.DictWriter(eval_stream, fieldnames=[
                                'episode', 'return', 'discounted_return', 'fat_loss', 'lean_loss', 'final_adaptation'],
                                extrasaction='ignore')
                            eval_writer.writerow({'episode': episode, **evaluation})
                        plotter.refresh()
                    else:
                        plotter.pump()
                if episode % args.save_every == 0:
                    agent.save(output / 'latest_model.pt', metadata={**metadata, 'episode': episode})
                if episode == 1 or episode % args.log_every == 0 or episode == args.episodes:
                    print(f'episode={episode} steps={agent.env_steps} updates={agent.updates} '
                          f'return={total:.3f} epsilon={agent.epsilon:.3f}', flush=True)
        env.close()
        agent.save(output / 'final_model.pt', metadata={**metadata, 'episode': args.episodes})
        if agent.updates == 0:
            print('WARNING: no optimizer updates; increase episodes or lower learning-starts.', flush=True)
    summaries = evaluate_policies(agent, output, beta=beta, seed=seed, gamma=settings.gamma)
    report = {'beta': beta, 'seed': seed, 'gamma': settings.gamma, 'updates': agent.updates,
              'elapsed_seconds': time.perf_counter() - started, 'policies': summaries}
    (output / 'evaluation_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    for name, summary in summaries.items():
        print(f"{name}: return={summary['return']:.3f} discounted={summary['discounted_return']:.3f} "
              f"fat_loss={summary['fat_loss']:.3f} adaptation={summary['final_adaptation']:.3f}")
    if not args.no_plots:
        plot_comparison(output)
    print(f'Results: {output}', flush=True)
    if plotter:
        plotter.finish()
    return output


if __name__ == '__main__':
    main()
