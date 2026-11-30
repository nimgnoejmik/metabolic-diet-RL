"""안정화 Double DQN 최종 분석: (1) beta=5,10 lr/epsilon 튜닝 비교, (2) beta=10 대사 적응 ON/OFF 비교.

기존 results/stabilized_eval/beta_{5,10}/ 의 baseline_log.csv와 double_dqn_log.csv(base)를
재사용해 중복 학습을 피하고, 신규 조건만 학습한 뒤 비교 JSON과 PNG 그래프를 생성한다.

실행 예:
    python -u -m experiments.eval_final_analysis
    python -u -m experiments.eval_final_analysis --plot-only
"""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from agents.doubleDQN_agent import DoubleDQNAgent
from env.diet_env import DietEnv
from experiments.plot_results import calculate_metrics, read_log
from experiments.run_baseline import run_baseline
from experiments.run_rl import save_eval_csv

STABILIZED_DIR = PROJECT_ROOT / config.RESULTS_DIR / "stabilized_eval"

TUNING_CONFIGS = [
    {"id": "base", "label": "Base\n(1e-3, 0.99, 300ep)", "lr": 1e-3, "decay": 0.99, "episodes": 300},
    {"id": "low_lr", "label": "Low LR\n(3e-4, 0.992, 300ep)", "lr": 3e-4, "decay": 0.992, "episodes": 300},
    {"id": "slow_dec", "label": "Slow Decay\n(1e-3, 0.995, 500ep)", "lr": 1e-3, "decay": 0.995, "episodes": 500},
]


def train_double_dqn_custom(
    *,
    reward_beta: float,
    lr: float = 1e-3,
    epsilon_decay: float = 0.99,
    episodes: int = 300,
    adaptation_enabled: bool = True,
    tag: str = "",
):
    env = DietEnv(adaptation_enabled=adaptation_enabled, reward_beta=reward_beta)
    agent = DoubleDQNAgent(
        state_dim=config.STATE_DIM,
        action_dim=config.ACTION_DIM,
        lr=lr,
        gamma=0.99,
        use_double_dqn=True,
        seed=config.SEED,
    )
    epsilon = 1.0
    epsilon_min = 0.05

    for ep in range(1, episodes + 1):
        state, _ = env.reset(seed=config.SEED + ep)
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
        if ep % 100 == 0 or ep == 1 or ep == episodes:
            avg_loss = sum(losses) / len(losses) if losses else 0.0
            print(
                f"[{tag} | Ep {ep:3d}/{episodes}] "
                f"Reward: {total_reward:7.2f} | Avg Loss: {avg_loss:6.4f} | Eps: {epsilon:.3f}"
            )
    return env, agent


def _adaptation_from_last_row(row: dict) -> float:
    expected_bmr = config.BMR_INTERCEPT + config.BMR_LEAN_COEFFICIENT * row["lean_mass"]
    return max(0.0, expected_bmr - row["bmr"])


def _metrics_with_adapt(rows: list) -> dict:
    m = calculate_metrics(rows)
    m["final_adaptation"] = round(_adaptation_from_last_row(rows[-1]), 2)
    return m


def plot_tuning(tuning_data: dict, out_dir: Path) -> Path:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    betas = [5.0, 10.0]
    fig = Figure(figsize=(15, 8.5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)

    colors = ["#6b7280", "#2563eb", "#059669", "#dc2626"]
    bar_labels = ["Fixed\nbaseline"] + [c["label"] for c in TUNING_CONFIGS]
    x_pos = list(range(len(bar_labels)))

    for col, beta in enumerate(betas):
        entry = tuning_data[beta]
        rewards = [entry["baseline"]["metrics"]["total_reward"]] + [
            entry[c["id"]]["metrics"]["total_reward"] for c in TUNING_CONFIGS
        ]
        ax_r = axes[0, col]
        bars = ax_r.bar(x_pos, rewards, color=colors, width=0.55)
        for bar, val in zip(bars, rewards):
            va = "bottom" if val >= 0 else "top"
            offset = 0.35 if val >= 0 else -0.35
            ax_r.text(bar.get_x() + bar.get_width() / 2.0, val + offset, f"{val:.2f}", ha="center", va=va, fontsize=9)
        ax_r.axhline(0.0, color="#374151", linewidth=0.8)
        ax_r.set_xticks(x_pos, bar_labels, fontsize=8.5)
        ax_r.set_ylabel("Total Reward (90 days)")
        ax_r.set_title(f"Double DQN Tuning Reward (reward_beta={int(beta)})")
        ax_r.grid(axis="y", alpha=0.2)

        # 하단: 설정별 행동 분포 누적 막대
        ax_a = axes[1, col]
        act_colors = ["#dc2626", "#f59e0b", "#10b981", "#2563eb"]
        cfg_pos = list(range(len(TUNING_CONFIGS)))
        bottoms = [0] * len(TUNING_CONFIGS)
        for act_id in range(config.ACTION_DIM):
            counts = [entry[c["id"]]["metrics"]["action_counts"][act_id] for c in TUNING_CONFIGS]
            ax_a.bar(
                cfg_pos,
                counts,
                bottom=bottoms,
                width=0.5,
                color=act_colors[act_id],
                label=f"{act_id}: {config.ACTION_NAMES[act_id]}",
            )
            bottoms = [b + c for b, c in zip(bottoms, counts)]
        ax_a.set_xticks(cfg_pos, [c["label"] for c in TUNING_CONFIGS], fontsize=8.5)
        ax_a.set_ylabel("Days (out of 90)")
        ax_a.set_title(f"Action Distribution by Hyperparameters (beta={int(beta)})")
        ax_a.grid(axis="y", alpha=0.2)
        if col == 0:
            ax_a.legend(fontsize=8)

    fig.suptitle("Stabilized Double DQN: Learning Rate & Epsilon Decay Tuning (beta=5, 10)", fontsize=14)
    img_path = out_dir / "tuning_comparison.png"
    fig.savefig(img_path, dpi=140, facecolor="white")
    fig.clear()
    return img_path


def plot_ablation(ablation_data: dict, out_dir: Path) -> Path:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(15, 5.2), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)

    on_rows = ablation_data["adapt_on"]["rows"]
    off_rows = ablation_data["adapt_off"]["rows"]
    days = [r["day"] for r in on_rows]

    # 1. 일별 섭취 칼로리 비교
    axes[0].step(days, [r["intake_kcal"] for r in off_rows], where="post", color="#6b7280", linestyle="--", linewidth=1.8, label="Adaptation OFF")
    axes[0].step(days, [r["intake_kcal"] for r in on_rows], where="post", color="#dc2626", linewidth=1.8, label="Adaptation ON")
    axes[0].set_title("Daily Calorie Intake (beta=10)")
    axes[0].set_xlabel("Day")
    axes[0].set_ylabel("Intake (kcal/day)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.2)

    # 2. 일별 BMR 궤적 비교
    axes[1].plot(days, [r["bmr"] for r in off_rows], color="#6b7280", linestyle="--", linewidth=1.8, label="Adaptation OFF")
    axes[1].plot(days, [r["bmr"] for r in on_rows], color="#dc2626", linewidth=1.8, label="Adaptation ON")
    axes[1].set_title("Daily BMR Trajectory (beta=10)")
    axes[1].set_xlabel("Day")
    axes[1].set_ylabel("BMR (kcal/day)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.2)

    # 3. 행동 분포 비교 (OFF vs ON)
    act_colors = ["#dc2626", "#f59e0b", "#10b981", "#2563eb"]
    pos = [0, 1]
    bottoms = [0, 0]
    for act_id in range(config.ACTION_DIM):
        counts = [
            ablation_data["adapt_off"]["metrics"]["action_counts"][act_id],
            ablation_data["adapt_on"]["metrics"]["action_counts"][act_id],
        ]
        axes[2].bar(pos, counts, bottom=bottoms, width=0.45, color=act_colors[act_id], label=f"{act_id}: {config.ACTION_NAMES[act_id]}")
        bottoms = [b + c for b, c in zip(bottoms, counts)]
    axes[2].set_xticks(pos, ["Adaptation OFF\n(No metabolic penalty)", "Adaptation ON\n(beta=10 penalty)"])
    axes[2].set_ylabel("Days (out of 90)")
    axes[2].set_title("Action Shift: Adaptation OFF vs. ON")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.2)

    fig.suptitle("Metabolic Adaptation Ablation: Why Dynamic Dieting Emerges (Double DQN, beta=10)", fontsize=13.5)
    img_path = out_dir / "ablation_comparison.png"
    fig.savefig(img_path, dpi=140, facecolor="white")
    fig.clear()
    return img_path


def run_final_analysis(*, plot_only: bool = False):
    tuning_dir = STABILIZED_DIR / "tuning"
    ablation_dir = STABILIZED_DIR / "ablation"
    tuning_dir.mkdir(parents=True, exist_ok=True)
    ablation_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tuning comparison on beta=5, 10
    tuning_data = {}
    tuning_summary = {}
    for beta in (5.0, 10.0):
        b_tag = f"beta_{int(beta)}"
        base_csv = STABILIZED_DIR / b_tag / "baseline_log.csv"
        base_dqn_csv = STABILIZED_DIR / b_tag / "double_dqn_log.csv"

        if not plot_only and not base_csv.exists():
            run_baseline(base_csv, seed=config.SEED, reward_beta=beta, overwrite=True)

        entry = {}
        b_rows = read_log(base_csv)
        entry["baseline"] = {"rows": b_rows, "metrics": _metrics_with_adapt(b_rows)}

        for cfg in TUNING_CONFIGS:
            csv_path = base_dqn_csv if cfg["id"] == "base" else tuning_dir / f"{b_tag}_{cfg['id']}.csv"
            if not plot_only and (cfg["id"] != "base" or not csv_path.exists()):
                print(f"\n=== Tuning: {b_tag} | {cfg['id']} (lr={cfg['lr']}, dec={cfg['decay']}, ep={cfg['episodes']}) ===")
                env, agent = train_double_dqn_custom(
                    reward_beta=beta,
                    lr=cfg["lr"],
                    epsilon_decay=cfg["decay"],
                    episodes=cfg["episodes"],
                    adaptation_enabled=True,
                    tag=f"{b_tag}:{cfg['id']}",
                )
                save_eval_csv(env, agent, str(csv_path))
            rows = read_log(csv_path)
            entry[cfg["id"]] = {"rows": rows, "metrics": _metrics_with_adapt(rows)}

        tuning_data[beta] = entry
        tuning_summary[b_tag] = {k: v["metrics"] for k, v in entry.items()}

    tuning_img = plot_tuning(tuning_data, tuning_dir)
    tuning_json = tuning_dir / "tuning_summary.json"
    tuning_json.write_text(json.dumps(tuning_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Metabolic adaptation ON vs OFF ablation (beta=10)
    on_csv = STABILIZED_DIR / "beta_10" / "double_dqn_log.csv"
    off_csv = ablation_dir / "beta_10_adapt_off_double_dqn.csv"
    if not plot_only:
        print("\n=== Ablation: beta=10 | adaptation_enabled=False (Double DQN, 300ep) ===")
        env_off, agent_off = train_double_dqn_custom(
            reward_beta=10.0,
            lr=1e-3,
            epsilon_decay=0.99,
            episodes=300,
            adaptation_enabled=False,
            tag="ablation:adapt_off",
        )
        save_eval_csv(env_off, agent_off, str(off_csv))

    on_rows = read_log(on_csv)
    off_rows = read_log(off_csv)
    ablation_data = {
        "adapt_on": {"rows": on_rows, "metrics": _metrics_with_adapt(on_rows)},
        "adapt_off": {"rows": off_rows, "metrics": _metrics_with_adapt(off_rows)},
    }
    ablation_img = plot_ablation(ablation_data, ablation_dir)
    ablation_json = ablation_dir / "ablation_summary.json"
    ablation_json.write_text(
        json.dumps({k: v["metrics"] for k, v in ablation_data.items()}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== FINAL TUNING SUMMARY ===")
    for b_tag, metrics_map in tuning_summary.items():
        print(f"[{b_tag}]")
        for k, m in metrics_map.items():
            print(
                f"  {k:10s} | reward={m['total_reward']:7.2f} | fat_loss={m['fat_loss']:4.2f}kg | "
                f"bmr={m['final_bmr']:6.1f} | adapt={m['final_adaptation']:5.1f} | acts={m['action_counts']}"
            )
    print("\n=== ABLATION SUMMARY (beta=10, Double DQN) ===")
    for k, v in ablation_data.items():
        m = v["metrics"]
        print(
            f"  {k:10s} | reward={m['total_reward']:7.2f} | fat_loss={m['fat_loss']:4.2f}kg | "
            f"bmr={m['final_bmr']:6.1f} | adapt={m['final_adaptation']:5.1f} | acts={m['action_counts']}"
        )
    print(f"\nTuning graph: {tuning_img}")
    print(f"Ablation graph: {ablation_img}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args(argv)
    run_final_analysis(plot_only=args.plot_only)


if __name__ == "__main__":
    main()
