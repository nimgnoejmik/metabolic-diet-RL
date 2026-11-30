"""안정화 Double DQN(beta=10) 에피소드별 학습 곡선(lr / epsilon_decay) 및 멀티 시드(42, 43, 44) 분리 검증.

실행 예:
    python -u -m experiments.eval_curves_and_seeds
    python -u -m experiments.eval_curves_and_seeds --plot-only
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from agents.doubleDQN_agent import DoubleDQNAgent
from env.diet_env import DietEnv
from experiments.plot_results import calculate_metrics, read_log
from experiments.run_baseline import run_baseline
from experiments.run_rl import save_eval_csv

OUT_DIR = PROJECT_ROOT / config.RESULTS_DIR / "stabilized_eval" / "curves_and_seeds"


def train_with_history(*, beta: float, lr: float, decay: float, episodes: int, seed: int, tag: str):
    env = DietEnv(reward_beta=beta)
    agent = DoubleDQNAgent(
        state_dim=config.STATE_DIM,
        action_dim=config.ACTION_DIM,
        lr=lr,
        gamma=0.99,
        use_double_dqn=True,
        seed=seed,
    )
    epsilon = 1.0
    epsilon_min = 0.05
    ep_rewards = []
    ep_losses = []

    for ep in range(1, episodes + 1):
        state, _ = env.reset(seed=seed + ep)
        total_reward = 0.0
        losses = []
        done = False
        while not done:
            action = agent.select_action(state, epsilon=epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.store_transition(state, action, reward, next_state, done)
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)
            state = next_state
            total_reward += reward

        avg_loss = float(sum(losses) / len(losses)) if losses else 0.0
        ep_rewards.append(round(float(total_reward), 3))
        ep_losses.append(round(avg_loss, 5))
        epsilon = max(epsilon_min, epsilon * decay)

        if ep % 100 == 0 or ep == 1 or ep == episodes:
            print(f"[{tag} | Ep {ep:3d}/{episodes}] Reward: {total_reward:7.2f} | Loss: {avg_loss:6.4f} | Eps: {epsilon:.3f}")

    return env, agent, ep_rewards, ep_losses


def _moving_avg(values, window: int = 20):
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    padded = np.pad(arr, (window - 1, 0), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def plot_lr_decay_curves(data: dict, baseline_reward: float, out_dir: Path) -> Path:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(15, 5.6), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)

    episodes = np.arange(1, len(data["base"]["rewards"]) + 1)

    # Panel 1: Learning Rate 비교
    lr_specs = [
        ("lr_3e-4", "lr = 3e-4", "#059669"),
        ("base", "lr = 1e-3 (base)", "#1d4ed8"),
        ("lr_3e-3", "lr = 3e-3", "#dc2626"),
    ]
    axes[0].axhline(baseline_reward, color="#6b7280", linestyle="--", linewidth=1.4, label=f"Fixed baseline ({baseline_reward:.2f})")
    for key, label, color in lr_specs:
        r = data[key]["rewards"]
        ev = data[key]["eval_metrics"]["total_reward"]
        axes[0].plot(episodes, r, color=color, alpha=0.14, linewidth=0.9)
        axes[0].plot(episodes, _moving_avg(r, 20), color=color, linewidth=2.1, label=f"{label}  (eval: {ev:+.2f})")
    axes[0].set_title("Learning Rate Comparison (decay=0.99, beta=10)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Episode Reward (20-ep MA)")
    axes[0].legend(fontsize=8.5, loc="lower right")
    axes[0].grid(alpha=0.2)

    # Panel 2: Epsilon Decay 비교
    dec_specs = [
        ("dec_0.975", "decay = 0.975 (fast)", "#d97706"),
        ("base", "decay = 0.990 (base)", "#1d4ed8"),
        ("dec_0.995", "decay = 0.995 (slow)", "#7c3aed"),
    ]
    axes[1].axhline(baseline_reward, color="#6b7280", linestyle="--", linewidth=1.4, label=f"Fixed baseline ({baseline_reward:.2f})")
    for key, label, color in dec_specs:
        r = data[key]["rewards"]
        ev = data[key]["eval_metrics"]["total_reward"]
        axes[1].plot(episodes, r, color=color, alpha=0.14, linewidth=0.9)
        axes[1].plot(episodes, _moving_avg(r, 20), color=color, linewidth=2.1, label=f"{label}  (eval: {ev:+.2f})")
    axes[1].set_title("Epsilon Decay Comparison (lr=1e-3, beta=10)")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Episode Reward (20-ep MA)")
    axes[1].legend(fontsize=8.5, loc="lower right")
    axes[1].grid(alpha=0.2)

    fig.suptitle("Stabilized Double DQN Learning Curves: Learning Rate & Epsilon Decay (beta=10, SEED=42)", fontsize=13.5)
    img_path = out_dir / "lr_decay_curves.png"
    fig.savefig(img_path, dpi=140, facecolor="white")
    fig.clear()
    return img_path


def plot_multiseed_validation(data: dict, baseline_reward: float, out_dir: Path) -> Path:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    seed_keys = [("base", 42), ("seed_43", 43), ("seed_44", 44)]
    ma_curves = np.array([_moving_avg(data[k]["rewards"], 20) for k, _ in seed_keys])
    episodes = np.arange(1, ma_curves.shape[1] + 1)
    mean_curve = ma_curves.mean(axis=0)
    std_curve = ma_curves.std(axis=0)

    eval_rewards = [data[k]["eval_metrics"]["total_reward"] for k, _ in seed_keys]
    eval_mean = float(np.mean(eval_rewards))
    eval_std = float(np.std(eval_rewards))

    fig = Figure(figsize=(15, 5.4), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)

    # Panel 1: 3-seed learning curve (mean ± std)
    axes[0].axhline(baseline_reward, color="#6b7280", linestyle="--", linewidth=1.5, label=f"Fixed baseline ({baseline_reward:.2f})")
    for idx, (k, s) in enumerate(seed_keys):
        axes[0].plot(episodes, ma_curves[idx], color="#93c5fd", linewidth=1.2, alpha=0.85, label=f"Seed {s} (eval: {eval_rewards[idx]:+.2f})")
    axes[0].fill_between(episodes, mean_curve - std_curve, mean_curve + std_curve, color="#2563eb", alpha=0.18)
    axes[0].plot(episodes, mean_curve, color="#1d4ed8", linewidth=2.4, label="3-Seed Mean (20-ep MA)")
    axes[0].set_title("Multi-Seed Training Curve (Seeds 42, 43, 44)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Episode Reward (20-ep MA)")
    axes[0].legend(fontsize=8.5, loc="lower right")
    axes[0].grid(alpha=0.2)

    # Panel 2: Final evaluation bar (Baseline vs Seeds vs Mean±Std)
    labels = ["Fixed\nbaseline", "Seed 42", "Seed 43", "Seed 44", "3-Seed\nMean ± Std"]
    values = [baseline_reward] + eval_rewards + [eval_mean]
    colors = ["#6b7280", "#60a5fa", "#60a5fa", "#60a5fa", "#1d4ed8"]
    x_pos = np.arange(len(labels))
    bars = axes[1].bar(x_pos, values, color=colors, width=0.55)
    axes[1].errorbar(x_pos[-1], eval_mean, yerr=eval_std, fmt="none", ecolor="#102a43", elinewidth=2.0, capsize=6)
    axes[1].axhline(0.0, color="#374151", linewidth=0.8)
    for idx, (bar, val) in enumerate(zip(bars, values)):
        y_off = (eval_std + 0.5) if idx == len(values) - 1 else (0.4 if val >= 0 else -0.4)
        va = "bottom" if (idx == len(values) - 1 or val >= 0) else "top"
        txt = f"{val:+.2f}\n(±{eval_std:.2f})" if idx == len(values) - 1 else f"{val:+.2f}"
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, val + y_off, txt, ha="center", va=va, fontsize=8.8, fontweight="bold" if idx == len(values) - 1 else "normal")
    axes[1].set_xticks(x_pos, labels, fontsize=9)
    axes[1].set_ylabel("Final Evaluation Reward (ε=0, 90 days)")
    axes[1].set_title("Multi-Seed Final Evaluation Reproducibility (beta=10)")
    axes[1].grid(axis="y", alpha=0.2)

    fig.suptitle("Multi-Seed Reproducibility Check: Stabilized Double DQN (beta=10, lr=1e-3, decay=0.99)", fontsize=13.5)
    img_path = out_dir / "multiseed_validation.png"
    fig.savefig(img_path, dpi=140, facecolor="white")
    fig.clear()
    return img_path


def run_all(*, beta: float = 10.0, episodes: int = 300, plot_only: bool = False):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hist_path = OUT_DIR / "curves_and_seeds_summary.json"
    base_csv = PROJECT_ROOT / config.RESULTS_DIR / "stabilized_eval" / "beta_10" / "baseline_log.csv"
    if not base_csv.exists():
        run_baseline(base_csv, seed=config.SEED, reward_beta=beta, overwrite=True)
    baseline_reward = calculate_metrics(read_log(base_csv))["total_reward"]

    run_specs = [
        {"key": "base", "lr": 1e-3, "decay": 0.990, "seed": 42},
        {"key": "lr_3e-4", "lr": 3e-4, "decay": 0.990, "seed": 42},
        {"key": "lr_3e-3", "lr": 3e-3, "decay": 0.990, "seed": 42},
        {"key": "dec_0.975", "lr": 1e-3, "decay": 0.975, "seed": 42},
        {"key": "dec_0.995", "lr": 1e-3, "decay": 0.995, "seed": 42},
        {"key": "seed_43", "lr": 1e-3, "decay": 0.990, "seed": 43},
        {"key": "seed_44", "lr": 1e-3, "decay": 0.990, "seed": 44},
    ]

    if plot_only:
        saved = json.loads(hist_path.read_text(encoding="utf-8"))
        data = saved["runs"]
    else:
        data = {}
        for spec in run_specs:
            k = spec["key"]
            print(f"\n=== Running {k} (lr={spec['lr']}, decay={spec['decay']}, seed={spec['seed']}) ===")
            env, agent, rewards, losses = train_with_history(
                beta=beta, lr=spec["lr"], decay=spec["decay"], episodes=episodes, seed=spec["seed"], tag=k
            )
            eval_csv = OUT_DIR / f"eval_{k}.csv"
            save_eval_csv(env, agent, str(eval_csv))
            eval_metrics = calculate_metrics(read_log(eval_csv))
            data[k] = {
                "lr": spec["lr"],
                "decay": spec["decay"],
                "seed": spec["seed"],
                "rewards": rewards,
                "losses": losses,
                "eval_metrics": eval_metrics,
            }
        hist_path.write_text(
            json.dumps({"beta": beta, "episodes": episodes, "baseline_reward": baseline_reward, "runs": data}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    img_curves = plot_lr_decay_curves(data, baseline_reward, OUT_DIR)
    img_seeds = plot_multiseed_validation(data, baseline_reward, OUT_DIR)

    print("\n=== SUMMARY (beta=10, Stabilized Double DQN) ===")
    print(f"Fixed baseline: reward={baseline_reward:+.2f}")
    for spec in run_specs:
        k = spec["key"]
        m = data[k]["eval_metrics"]
        print(f"  {k:10s} | eval_reward={m['total_reward']:+7.2f} | fat_loss={m['fat_loss']:4.2f}kg | bmr={m['final_bmr']:6.1f} | acts={m['action_counts']}")
    s_vals = [data[k]["eval_metrics"]["total_reward"] for k in ("base", "seed_43", "seed_44")]
    print(f"3-Seed Mean ± Std: {np.mean(s_vals):+.2f} ± {np.std(s_vals):.2f}")
    print(f"Curves graph: {img_curves}")
    print(f"Seeds graph:  {img_seeds}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args(argv)
    run_all(plot_only=args.plot_only)


if __name__ == "__main__":
    main()
