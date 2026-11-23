"""Live training curves and portable PNG reports; no extra dashboard server."""
import argparse
import csv
import json
from pathlib import Path
import warnings

import numpy as np


POLICY_LABELS = {
    'dqn': 'DQN (greedy)', 'fixed_0': 'Strong cut', 'fixed_1': 'Moderate cut',
    'fixed_2': 'Maintain', 'fixed_3': 'Refeed', 'random': 'Random',
}
COLORS = ['#2563eb', '#dc2626', '#d97706', '#059669', '#9333ea', '#64748b']


def read_rows(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def values(rows, key):
    return np.array([float(row[key]) if row.get(key) not in (None, '') else np.nan
                     for row in rows], dtype=float)


def rolling_mean(data, window=20):
    """Trailing average with a shorter initial window; no future leakage."""
    data = np.asarray(data, dtype=float)
    valid = np.isfinite(data)
    totals = np.r_[0., np.cumsum(np.where(valid, data, 0.))]
    counts = np.r_[0, np.cumsum(valid)]
    ends = np.arange(1, len(data) + 1)
    starts = np.maximum(0, ends - window)
    denominator = counts[ends] - counts[starts]
    return np.divide(totals[ends] - totals[starts], denominator,
                     out=np.full(len(data), np.nan), where=denominator > 0)


def save_png(figure, path):
    """Readers see either the previous complete image or the next one."""
    path = Path(path)
    temporary = path.with_suffix('.tmp.png')
    figure.savefig(temporary, dpi=140, facecolor='white')
    temporary.replace(path)


class TrainingPlotter:
    def __init__(self, output, *, live=False):
        import matplotlib
        if not live:
            matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        self.plt = plt
        self.output = Path(output)
        self.live = live
        if live and ('inline' in matplotlib.get_backend().lower() or
                     matplotlib.get_backend().lower() in ('agg', 'pdf', 'svg', 'ps', 'cairo', 'template')):
            warnings.warn('No interactive GUI backend; saving PNG graphs instead.', stacklevel=2)
            self.live = False
        if self.live:
            plt.ion()
        self.figure, self.axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
        if self.live:
            plt.show(block=False)

    def refresh(self):
        path = self.output / 'training_log.csv'
        if not path.exists():
            return
        rows = read_rows(path)
        if not rows:
            return
        episodes = values(rows, 'episode')
        for ax in self.axes.flat:
            ax.clear()
            ax.grid(alpha=.18)
            ax.set_xlabel('Episode')
        ax = self.axes[0, 0]
        rewards = values(rows, 'return')
        ax.plot(episodes, rewards, color=COLORS[0], alpha=.2, label='Training (exploration)')
        ax.plot(episodes, rolling_mean(rewards), color=COLORS[0], label='Training: trailing 20')
        evaluation = self.output / 'evaluation_log.csv'
        if evaluation.exists():
            evaluated = read_rows(evaluation)
            if evaluated:
                ax.plot(values(evaluated, 'episode'), values(evaluated, 'return'),
                        color=COLORS[1], marker='o', markersize=3, label='Greedy evaluation')
        ax.set_title('Reward per 90-day episode (undiscounted)')
        ax.set_ylabel('Reward sum')
        ax.legend(fontsize=8)
        ax = self.axes[0, 1]
        losses = values(rows, 'mean_loss')
        ax.plot(episodes, losses, color=COLORS[4], alpha=.3)
        ax.plot(episodes, rolling_mean(losses), color=COLORS[4])
        ax.set_title('DQN loss: trailing 20 episodes')
        ax.set_ylabel('Huber loss')
        if not np.any(np.isfinite(losses)):
            ax.text(.5, .5, 'Collecting initial experience', ha='center', transform=ax.transAxes)
        ax = self.axes[1, 0]
        ax.plot(episodes, values(rows, 'epsilon'), color=COLORS[2])
        ax.set_ylim(-.03, 1.03)
        ax.set_title('Exploration rate')
        ax.set_ylabel('Epsilon')
        ax = self.axes[1, 1]
        ax.plot(episodes, rolling_mean(values(rows, 'fat_loss')), color=COLORS[3], label='Fat loss')
        ax.plot(episodes, rolling_mean(values(rows, 'lean_loss')), color=COLORS[2], label='Lean loss')
        ax.set_title('Training body changes: trailing 20 episodes')
        ax.set_ylabel('Loss over 90 days (kg)')
        ax.legend(fontsize=8)
        self.figure.suptitle(f'Diet DQN | episode {int(episodes[-1])} | {self.output.name}', fontsize=12)
        save_png(self.figure, self.output / 'training_curves.png')
        self.pump()

    def pump(self):
        if self.live and self.plt.fignum_exists(self.figure.number):
            self.figure.canvas.draw_idle()
            self.plt.pause(.001)

    def finish(self):
        if self.live and self.plt.fignum_exists(self.figure.number):
            self.plt.ioff()
            self.plt.show(block=True)
        else:
            self.plt.close(self.figure)


def plot_comparison(output):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    output = Path(output)
    report = json.loads((output / 'evaluation_summary.json').read_text(encoding='utf-8'))
    policies = list(report['policies'])
    rows = {name: read_rows(output / f'{name}_diagnostics.csv') for name in policies}
    figure = Figure(figsize=(14, 10), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 3)
    colors = dict(zip(policies, COLORS))
    ax = axes[0, 0]
    ax.barh([POLICY_LABELS.get(p, p) for p in policies],
            [report['policies'][p]['return'] for p in policies],
            color=[colors[p] for p in policies])
    ax.invert_yaxis()
    ax.axvline(0, color='#94a3b8', linewidth=.8)
    ax.set_title('Evaluation reward (undiscounted)')
    ax.set_xlabel('90-day reward sum')
    for ax, key, title, unit in [
        (axes[0, 1], 'fat_mass', 'Fat mass', 'kg'),
        (axes[0, 2], 'lean_mass', 'Lean mass', 'kg'),
        (axes[1, 0], 'adaptation', 'Additional adaptation', 'kcal/day'),
    ]:
        for p in policies:
            ax.plot(values(rows[p], 'day'), values(rows[p], key),
                    color=colors[p], label=POLICY_LABELS.get(p, p),
                    linewidth=2.5 if p == 'dqn' else 1.2,
                    linestyle='--' if p == 'dqn' else '-')
        ax.set_title(title)
        ax.set_xlabel('Day')
        ax.set_ylabel(unit)
        ax.grid(alpha=.18)
    axes[0, 1].legend(fontsize=7)
    dqn = rows['dqn']
    days = values(dqn, 'day')
    ax = axes[1, 1]
    ax.plot(days, values(dqn, 'intake_kcal'), color=COLORS[0], label='Intake')
    ax.plot(days, values(dqn, 'tdee'), color=COLORS[2], label='Start-of-day TDEE')
    ax.set_title('DQN: intake and expenditure')
    ax.set_ylabel('kcal/day')
    ax.set_xlabel('Day')
    ax.legend(fontsize=8)
    ax.grid(alpha=.18)
    ax = axes[1, 2]
    ax.step(days, values(dqn, 'action'), where='mid', color=COLORS[0])
    ax.set_yticks(range(4), ['Strong cut', 'Moderate cut', 'Maintain', 'Refeed'])
    ax.set_ylim(-.3, 3.3)
    ax.set_xlabel('Day')
    ax.set_title('DQN: greedy action schedule')
    ax.grid(alpha=.18)
    figure.suptitle(f"90-day evaluation | beta={report['beta']:g}, seed={report['seed']}, "
                   f"gamma={report['gamma']:g}", fontsize=14)
    save_png(figure, output / 'policy_comparison.png')
    figure.clear()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='One run folder containing CSV/JSON logs')
    parser.add_argument('--show', action='store_true', help='Open the training graph in a GUI window')
    args = parser.parse_args(argv)
    if not args.run_dir.is_dir():
        parser.error('run_dir does not exist')
    plotter = None
    if (args.run_dir / 'training_log.csv').exists():
        plotter = TrainingPlotter(args.run_dir, live=args.show)
        plotter.refresh()
    if (args.run_dir / 'evaluation_summary.json').exists():
        plot_comparison(args.run_dir)
    if plotter:
        plotter.finish()
    print(f'Graphs saved to {args.run_dir.resolve()}')


if __name__ == '__main__':
    main()
