"""안정화 Double DQN + Soft Target Update(Polyak tau=0.005) + Best-Checkpoint 검증.

기존 한계로 확인된 두 구간을 직접 개선 검증한다:
1) beta=5 (SEED=42): 후반 정책 퇴화를 막고 고정 식단(15.87)을 역전하는지 확인
2) beta=10 (SEED=42, 43, 44): 3-시드 평균 보상 상승 및 분산(±5.17) 축소 확인

실행 예:
    python -u -m experiments.eval_soft_best_ckpt
    python -u -m experiments.eval_soft_best_ckpt --plot-only
"""

import argparse
import copy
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
from experiments.run_rl import save_eval_csv

STABILIZED_DIR = PROJECT_ROOT / config.RESULTS_DIR / "stabilized_eval"
OUT_DIR = STABILIZED_DIR / "soft_best_ckpt"


def _quick_eval_reward(agent: DoubleDQNAgent, beta: float) -> float:
    eval_env = DietEnv(reward_beta=beta)
    state, _ = eval_env.reset(seed=config.SEED)
    total = 0.0
    done = False
    while not done:
        action = agent.select_action(state, epsilon=0.0)
        state, reward, terminated, truncated, _ = eval_env.step(action)
        done = terminated or truncated
        total += reward
    return float(total)


def train_soft_best_ckpt(*, beta: float, seed: int, episodes: int = 300, tau: float = 0.005, eval_every: int = 10, use_double_dqn: bool = True, tag: str = ""):
    env = DietEnv(reward_beta=beta)
    agent = DoubleDQNAgent(
        state_dim=config.STATE_DIM,
        action_dim=config.ACTION_DIM,
        lr=1e-3,
        gamma=0.99,
        tau=tau,
        use_double_dqn=use_double_dqn,
        seed=seed,
    )
    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.99

    best_eval_reward = -float("inf")
    best_ep = 0
    best_state_dict = copy.deepcopy(agent.q_net.state_dict())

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

        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if ep % eval_every == 0 or ep == episodes:
            eval_r = _quick_eval_reward(agent, beta)
            if eval_r > best_eval_reward:
                best_eval_reward = eval_r
                best_ep = ep
                best_state_dict = copy.deepcopy(agent.q_net.state_dict())

        if ep % 100 == 0 or ep == 1 or ep == episodes:
            avg_loss = sum(losses) / len(losses) if losses else 0.0
            print(
                f"[{tag} | Ep {ep:3d}/{episodes}] "
                f"Train: {total_reward:7.2f} | BestEval: {best_eval_reward:+7.2f} (ep {best_ep}) | Loss: {avg_loss:6.4f}"
            )

    agent.q_net.load_state_dict(best_state_dict)
    return env, agent, best_ep


def plot_soft_best_comparison(summary: dict, out_dir: Path) -> Path:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(15, 5.5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)

    # Panel 1: beta=5 비교 (Fixed vs Hard-Final vs Soft+BestCkpt)
    b5 = summary["beta_5"]
    labels_5 = ["Fixed\nbaseline", "Hard Sync\n(Last Ep)", "Soft Update +\nBest-Ckpt"]
    vals_5 = [b5["baseline_reward"], b5["hard_final_reward"], b5["soft_best"]["total_reward"]]
    cols_5 = ["#6b7280", "#60a5fa", "#059669"]
    bars5 = axes[0].bar(range(3), vals_5, color=cols_5, width=0.5)
    for bar, val in zip(bars5, vals_5):
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, val + 0.35, f"{val:+.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    axes[0].set_xticks(range(3), labels_5, fontsize=9.5)
    axes[0].set_ylabel("90-Day Evaluation Reward (ε=0)")
    axes[0].set_title(f"beta=5 Policy Recovery (Best at Ep {b5['best_ep']})")
    axes[0].grid(axis="y", alpha=0.2)

    # Panel 2: beta=10 3-시드 비교 (Fixed vs Hard-Final 3-Seed vs Soft+BestCkpt 3-Seed)
    b10 = summary["beta_10"]
    labels_10 = ["Fixed\nbaseline", "Hard Sync\n(3-Seed Mean±Std)", "Soft + Best-Ckpt\n(3-Seed Mean±Std)"]
    means_10 = [b10["baseline_reward"], b10["hard_3seed_mean"], b10["soft_3seed_mean"]]
    stds_10 = [0.0, b10["hard_3seed_std"], b10["soft_3seed_std"]]
    cols_10 = ["#6b7280", "#60a5fa", "#1d4ed8"]
    bars10 = axes[1].bar(range(3), means_10, color=cols_10, width=0.5)
    for idx in (1, 2):
        axes[1].errorbar(idx, means_10[idx], yerr=stds_10[idx], fmt="none", ecolor="#102a43", elinewidth=2.0, capsize=7)
    axes[1].axhline(0.0, color="#374151", linewidth=0.8)
    for idx, (bar, val, sd) in enumerate(zip(bars10, means_10, stds_10)):
        if idx == 0:
            axes[1].text(bar.get_x() + bar.get_width() / 2.0, val - 0.5, f"{val:+.2f}", ha="center", va="top", fontsize=10, fontweight="bold")
        else:
            axes[1].text(bar.get_x() + bar.get_width() / 2.0, val + sd + 0.45, f"{val:+.2f}\n(±{sd:.2f})", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[1].set_xticks(range(3), labels_10, fontsize=9.5)
    axes[1].set_ylabel("90-Day Evaluation Reward (ε=0)")
    axes[1].set_title("beta=10 Multi-Seed Mean ± Std (Seeds 42, 43, 44)")
    axes[1].grid(axis="y", alpha=0.2)

    fig.suptitle("Soft Target Update (τ=0.005) + Best-Checkpoint Improvement", fontsize=14)
    img_path = out_dir / "soft_best_comparison.png"
    fig.savefig(img_path, dpi=140, facecolor="white")
    fig.clear()
    return img_path


def run_eval(*, plot_only: bool = False):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_DIR / "soft_best_summary.json"

    if plot_only:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        b5_base = calculate_metrics(read_log(STABILIZED_DIR / "beta_5" / "baseline_log.csv"))["total_reward"]
        b5_hard = calculate_metrics(read_log(STABILIZED_DIR / "beta_5" / "double_dqn_log.csv"))["total_reward"]
        b10_base = calculate_metrics(read_log(STABILIZED_DIR / "beta_10" / "baseline_log.csv"))["total_reward"]
        prev_seeds = json.loads((STABILIZED_DIR / "curves_and_seeds" / "curves_and_seeds_summary.json").read_text(encoding="utf-8"))
        hard_seed_vals = [prev_seeds["runs"][k]["eval_metrics"]["total_reward"] for k in ("base", "seed_43", "seed_44")]

        print("\n=== Soft + Best-Ckpt: beta=5 (seed=42) ===")
        env5, agent5, best_ep5 = train_soft_best_ckpt(beta=5.0, seed=42, tag="b5:s42")
        csv5 = OUT_DIR / "beta_5_soft_best_s42.csv"
        save_eval_csv(env5, agent5, str(csv5))
        m5 = calculate_metrics(read_log(csv5))

        b10_seeds = {}
        for s in (42, 43, 44):
            print(f"\n=== Soft + Best-Ckpt: beta=10 (seed={s}) ===")
            env10, agent10, best_ep10 = train_soft_best_ckpt(beta=10.0, seed=s, tag=f"b10:s{s}")
            csv10 = OUT_DIR / f"beta_10_soft_best_s{s}.csv"
            save_eval_csv(env10, agent10, str(csv10))
            m10 = calculate_metrics(read_log(csv10))
            m10["best_ep"] = best_ep10
            b10_seeds[str(s)] = m10

        soft_seed_vals = [b10_seeds[str(s)]["total_reward"] for s in (42, 43, 44)]
        summary = {
            "tau": 0.005,
            "eval_every": 10,
            "episodes": 300,
            "beta_5": {
                "baseline_reward": round(b5_base, 3),
                "hard_final_reward": round(b5_hard, 3),
                "best_ep": best_ep5,
                "soft_best": m5,
            },
            "beta_10": {
                "baseline_reward": round(b10_base, 3),
                "hard_3seed_rewards": [round(v, 3) for v in hard_seed_vals],
                "hard_3seed_mean": round(float(np.mean(hard_seed_vals)), 3),
                "hard_3seed_std": round(float(np.std(hard_seed_vals)), 3),
                "soft_3seed_rewards": [round(v, 3) for v in soft_seed_vals],
                "soft_3seed_mean": round(float(np.mean(soft_seed_vals)), 3),
                "soft_3seed_std": round(float(np.std(soft_seed_vals)), 3),
                "seeds": b10_seeds,
            },
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    img_path = plot_soft_best_comparison(summary, OUT_DIR)
    print("\n=== SOFT UPDATE + BEST-CHECKPOINT SUMMARY ===")
    b5 = summary["beta_5"]
    print(f"[beta=5]  Fixed={b5['baseline_reward']:+.2f} | Hard-Last={b5['hard_final_reward']:+.2f} | Soft+Best={b5['soft_best']['total_reward']:+.2f} (ep {b5['best_ep']}, acts={b5['soft_best']['action_counts']})")
    b10 = summary["beta_10"]
    print(f"[beta=10] Fixed={b10['baseline_reward']:+.2f} | Hard 3-Seed={b10['hard_3seed_mean']:+.2f} ± {b10['hard_3seed_std']:.2f} | Soft+Best 3-Seed={b10['soft_3seed_mean']:+.2f} ± {b10['soft_3seed_std']:.2f}")
    for s in ("42", "43", "44"):
        m = b10["seeds"][s]
        print(f"   Seed {s}: reward={m['total_reward']:+.2f} (best ep {m['best_ep']}), fat_loss={m['fat_loss']:.2f}kg, acts={m['action_counts']}")
    print(f"Graph: {img_path}")


def plot_soft_three_way(three_way: dict, out_dir: Path) -> Path:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    betas = ["beta_1", "beta_5", "beta_10"]
    beta_labels = ["beta=1", "beta=5", "beta=10"]
    specs = [
        ("baseline", "Fixed baseline", "#6b7280"),
        ("single_dqn", "Single DQN (Soft+Best)", "#2563eb"),
        ("double_dqn", "Double DQN (Soft+Best)", "#dc2626"),
    ]
    fig = Figure(figsize=(15.5, 5.2), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)

    x = np.arange(len(betas))
    offsets = [-0.26, 0.0, 0.26]
    for ax, m_key, title, ylabel, zero_line in [
        (axes[0], "total_reward", "Total Reward (90 days)", "Reward sum", True),
        (axes[1], "fat_loss", "Fat Loss (90 days)", "Fat loss (kg)", False),
        (axes[2], "final_bmr", "Final BMR (Day 90)", "BMR (kcal/day)", False),
    ]:
        for off, (p_key, label, color) in zip(offsets, specs):
            vals = [three_way[b][p_key][m_key] for b in betas]
            bars = ax.bar(x + off, vals, width=0.25, color=color, label=label)
            for bar, val in zip(bars, vals):
                va = "bottom" if val >= 0 else "top"
                pad = (0.35 if m_key != "final_bmr" else 8.0) * (1 if val >= 0 else -1)
                fmt = f"{val:.1f}" if m_key == "final_bmr" else f"{val:.2f}"
                ax.text(bar.get_x() + bar.get_width() / 2.0, val + pad, fmt, ha="center", va=va, fontsize=7.5)
        ax.set_xticks(x, beta_labels)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        if m_key == "final_bmr":
            ax.set_ylim(1450, 1660)
        if zero_line:
            ax.axhline(0.0, color="#374151", linewidth=0.8)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Soft Update (τ=0.005) + Best-Checkpoint: Fixed vs. Single DQN vs. Double DQN (SEED=42)", fontsize=13.5)
    img_path = out_dir / "soft_three_way_comparison.png"
    fig.savefig(img_path, dpi=140, facecolor="white")
    fig.clear()
    return img_path


def run_soft_three_way(*, plot_only: bool = False):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "soft_three_way_summary.json"
    if plot_only:
        three_way = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        for beta in (5.0, 10.0):
            tag = f"single_b{int(beta)}:s42"
            print(f"\n=== Single DQN (Soft + Best-Ckpt): beta={int(beta)} (seed=42) ===")
            env, agent, best_ep = train_soft_best_ckpt(beta=beta, seed=42, use_double_dqn=False, tag=tag)
            csv_path = OUT_DIR / f"beta_{int(beta)}_single_soft_best_s42.csv"
            save_eval_csv(env, agent, str(csv_path))

        three_way = {
            "beta_1": {
                "baseline": calculate_metrics(read_log(STABILIZED_DIR / "beta_1" / "baseline_log.csv")),
                "single_dqn": calculate_metrics(read_log(STABILIZED_DIR / "beta_1" / "rl_log.csv")),
                "double_dqn": calculate_metrics(read_log(STABILIZED_DIR / "beta_1" / "double_dqn_log.csv")),
            },
            "beta_5": {
                "baseline": calculate_metrics(read_log(STABILIZED_DIR / "beta_5" / "baseline_log.csv")),
                "single_dqn": calculate_metrics(read_log(OUT_DIR / "beta_5_single_soft_best_s42.csv")),
                "double_dqn": calculate_metrics(read_log(OUT_DIR / "beta_5_soft_best_s42.csv")),
            },
            "beta_10": {
                "baseline": calculate_metrics(read_log(STABILIZED_DIR / "beta_10" / "baseline_log.csv")),
                "single_dqn": calculate_metrics(read_log(OUT_DIR / "beta_10_single_soft_best_s42.csv")),
                "double_dqn": calculate_metrics(read_log(OUT_DIR / "beta_10_soft_best_s42.csv")),
            },
        }
        json_path.write_text(json.dumps(three_way, indent=2, ensure_ascii=False), encoding="utf-8")

    img_path = plot_soft_three_way(three_way, OUT_DIR)
    print("\n=== SOFT+BEST THREE-WAY SUMMARY (SEED=42) ===")
    for b in ("beta_1", "beta_5", "beta_10"):
        bm = three_way[b]["baseline"]
        sm = three_way[b]["single_dqn"]
        dm = three_way[b]["double_dqn"]
        print(
            f"[{b:7s}] Reward: base={bm['total_reward']:+6.2f}, single={sm['total_reward']:+6.2f}, double={dm['total_reward']:+6.2f} | "
            f"Fat: {bm['fat_loss']:.2f}/{sm['fat_loss']:.2f}/{dm['fat_loss']:.2f} | "
            f"Single acts={sm['action_counts']} | Double acts={dm['action_counts']}"
        )
    print(f"Three-way graph: {img_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--three-way", action="store_true")
    args = parser.parse_args(argv)
    if args.three_way:
        run_soft_three_way(plot_only=args.plot_only)
    else:
        run_eval(plot_only=args.plot_only)


if __name__ == "__main__":
    main()
