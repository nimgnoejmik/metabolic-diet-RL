"""고정 식단 vs 단일 DQN vs Double DQN 3자 비교 평가 및 시각화.

기존 results/reward_beta_eval/beta_<값>/ 의 baseline_log.csv와 rl_log.csv(단일 DQN)를
재사용하고, 동일한 학습 조건(lr=1e-3, gamma=0.99, epsilon_decay=0.99, SEED=42)으로
Double DQN만 학습해 3자 비교 JSON과 그래프를 생성한다.

실행 예:
    python -m experiments.eval_double_dqn_comparison --betas 1 5 10 --episodes 300
    python -m experiments.eval_double_dqn_comparison --betas 1 5 10 --plot-only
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
from experiments.eval_reward_beta import DEFAULT_OUTPUT_DIR, _format_beta
from experiments.plot_results import calculate_metrics, read_log
from experiments.run_baseline import run_baseline
from experiments.run_rl import save_eval_csv, train_basic

DEFAULT_COMPARE_BETAS = (1.0, 5.0, 10.0)


def train_double_dqn(episodes: int = 300, reward_beta: float = config.REWARD_BETA):
    """단일 DQN(run_rl.train_basic)과 동일한 하이퍼파라미터로 Double DQN 학습."""
    env = DietEnv(reward_beta=reward_beta)
    agent = DoubleDQNAgent(
        state_dim=config.STATE_DIM,
        action_dim=config.ACTION_DIM,
        lr=1e-3,
        gamma=0.99,
        use_double_dqn=True,
        seed=config.SEED,
    )

    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.99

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

        if ep % 50 == 0 or ep == 1:
            avg_loss = sum(losses) / len(losses) if losses else 0.0
            print(
                f"[Double DQN | beta={_format_beta(reward_beta)} | Ep {ep:3d}/{episodes}] "
                f"Reward: {total_reward:7.2f} | Avg Loss: {avg_loss:8.3f} | Eps: {epsilon:.3f}"
            )

    return env, agent


def _adaptation_from_last_row(row: dict) -> float:
    expected_bmr = config.BMR_INTERCEPT + config.BMR_LEAN_COEFFICIENT * row["lean_mass"]
    return max(0.0, expected_bmr - row["bmr"])


def plot_three_way_comparison(runs: dict, output_dir: Path) -> Path:
    """beta별 고정 식단 · 단일 DQN · Double DQN 3자 비교 그래프 생성."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    betas = list(runs.keys())
    beta_labels = [f"beta={_format_beta(b)}" for b in betas]
    policy_specs = [
        ("baseline", "Fixed baseline", "#6b7280", "--"),
        ("single_dqn", "Single DQN", "#2563eb", "-"),
        ("double_dqn", "Double DQN", "#dc2626", "-"),
    ]

    figure = Figure(figsize=(16, 9.5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 3)

    # 상단 3개 패널: beta별 일별 BMR 궤적 (최대 3개 beta; 3개 미만이면 남은 칸 숨김)
    for idx in range(3):
        ax = axes[0, idx]
        if idx >= len(betas):
            ax.axis("off")
            continue
        beta = betas[idx]
        for key, label, color, style in policy_specs:
            rows = runs[beta][key]["rows"]
            ax.plot(
                [r["day"] for r in rows],
                [r["bmr"] for r in rows],
                color=color,
                linestyle=style,
                linewidth=1.9,
                label=label,
            )
        ax.set_title(f"Daily BMR (reward_beta={_format_beta(beta)})")
        ax.set_xlabel("Day")
        ax.set_ylabel("BMR (kcal/day)")
        ax.grid(alpha=0.2)
        if idx == 0:
            ax.legend(fontsize=8)

    # 하단 3개 패널: 누적 보상, 지방 감량, 최종 대사 적응량 3자 막대 비교
    x_pos = list(range(len(betas)))
    offsets = [-0.26, 0.0, 0.26]
    bar_width = 0.25

    for ax, metric_key, title, ylabel, draw_zero in [
        (axes[1, 0], "total_reward", "Total Reward (90 days)", "Reward sum", True),
        (axes[1, 1], "fat_loss", "Fat Loss (90 days)", "Fat loss (kg)", False),
        (axes[1, 2], "final_adaptation", "Final Metabolic Adaptation", "Adaptation (kcal/day)", False),
    ]:
        for offset, (key, label, color, _) in zip(offsets, policy_specs):
            values = [runs[b][key]["metrics"][metric_key] for b in betas]
            bars = ax.bar(
                [p + offset for p in x_pos],
                values,
                width=bar_width,
                color=color,
                label=label,
            )
            for bar, val in zip(bars, values):
                y_text = val + (0.4 if val >= 0 else -0.4)
                va = "bottom" if val >= 0 else "top"
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    y_text,
                    f"{val:.1f}",
                    ha="center",
                    va=va,
                    fontsize=7.5,
                )
        ax.set_xticks(x_pos, beta_labels)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        if draw_zero:
            ax.axhline(0.0, color="#374151", linewidth=0.8)
        ax.grid(axis="y", alpha=0.2)
    axes[1, 0].legend(fontsize=8)

    figure.suptitle("Fixed Baseline vs. Single DQN vs. Double DQN (Same Training Settings)", fontsize=14)
    image_path = output_dir / "three_way_comparison.png"
    figure.savefig(image_path, dpi=140, facecolor="white")
    figure.clear()
    return image_path


def run_three_way_eval(
    betas=DEFAULT_COMPARE_BETAS,
    *,
    episodes: int = 300,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    plot_only: bool = False,
):
    """기존 baseline/단일 DQN CSV 재사용 + Double DQN 학습 후 3자 비교 생성."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = {}
    summary_items = []

    for beta in betas:
        beta = float(beta)
        tag = f"beta_{_format_beta(beta)}"
        run_dir = output_dir / tag
        run_dir.mkdir(parents=True, exist_ok=True)

        base_csv = run_dir / Path(config.BASELINE_LOG_PATH).name
        single_csv = run_dir / Path(config.RL_LOG_PATH).name
        double_csv = run_dir / "double_dqn_log.csv"

        if not plot_only:
            if not base_csv.exists():
                run_baseline(base_csv, seed=config.SEED, reward_beta=beta, overwrite=True)
            if not single_csv.exists():
                s_env, s_agent = train_basic(episodes=episodes, reward_beta=beta)
                save_eval_csv(s_env, s_agent, str(single_csv))

            print(f"\n=== Double DQN evaluation: reward_beta={_format_beta(beta)} (episodes={episodes}) ===")
            d_env, d_agent = train_double_dqn(episodes=episodes, reward_beta=beta)
            save_eval_csv(d_env, d_agent, str(double_csv))

        base_rows = read_log(base_csv)
        single_rows = read_log(single_csv)
        double_rows = read_log(double_csv)

        entry = {}
        for key, rows in [
            ("baseline", base_rows),
            ("single_dqn", single_rows),
            ("double_dqn", double_rows),
        ]:
            metrics = calculate_metrics(rows)
            metrics["final_adaptation"] = round(_adaptation_from_last_row(rows[-1]), 2)
            entry[key] = {"rows": rows, "metrics": metrics}

        runs[beta] = entry
        summary_items.append({
            "reward_beta": beta,
            "run_dir": tag,
            "baseline": entry["baseline"]["metrics"],
            "single_dqn": entry["single_dqn"]["metrics"],
            "double_dqn": entry["double_dqn"]["metrics"],
        })

    image_path = plot_three_way_comparison(runs, output_dir)
    summary = {
        "episodes": episodes,
        "seed": config.SEED,
        "lr": 1e-3,
        "epsilon_decay": 0.99,
        "betas": [float(b) for b in betas],
        "results": summary_items,
    }
    summary_path = output_dir / "three_way_comparison.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Three-Way Comparison Summary (Baseline / Single DQN / Double DQN) ===")
    for item in summary_items:
        b = _format_beta(item["reward_beta"])
        base = item["baseline"]
        s = item["single_dqn"]
        d = item["double_dqn"]
        print(
            f"beta={b:>3s} | "
            f"Reward: base={base['total_reward']:6.2f}, single={s['total_reward']:6.2f}, double={d['total_reward']:6.2f} | "
            f"BMR: base={base['final_bmr']:6.1f}, single={s['final_bmr']:6.1f}, double={d['final_bmr']:6.1f} | "
            f"Single acts={s['action_counts']} | Double acts={d['action_counts']}"
        )
    print(f"\nThree-way graph: {image_path}")
    print(f"Three-way JSON: {summary_path}")
    return image_path, summary_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--betas", nargs="+", type=float, default=list(DEFAULT_COMPARE_BETAS))
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args(argv)
    run_three_way_eval(
        betas=args.betas,
        episodes=args.episodes,
        output_dir=args.output_dir,
        plot_only=args.plot_only,
    )


if __name__ == "__main__":
    main()
