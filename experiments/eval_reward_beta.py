"""단일 DQN 보상 파라미터(reward_beta)별 성능 평가 및 시각화.

실행 예:
    python -m experiments.eval_reward_beta
    python -m experiments.eval_reward_beta --betas 0 0.5 1 2 5 10 --episodes 300
"""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from experiments.plot_results import calculate_metrics, read_log
from experiments.run_baseline import run_baseline
from experiments.run_rl import save_eval_csv, train_basic

DEFAULT_BETAS = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / config.RESULTS_DIR / "reward_beta_eval"


def _format_beta(beta: float) -> str:
    return f"{beta:g}"


def plot_reward_beta_comparison(runs: dict, output_dir: Path) -> Path:
    """보상 파라미터별 단일 DQN 궤적·행동 분포·체성분·보상 비교 그래프 생성."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    betas = list(runs.keys())
    beta_labels = [f"beta={_format_beta(b)}" for b in betas]
    palette = ["#1d4ed8", "#0284c7", "#059669", "#d97706", "#dc2626", "#7c3aed"]
    action_colors = ["#dc2626", "#f59e0b", "#10b981", "#2563eb"]

    figure = Figure(figsize=(16, 10), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 3)

    # 1~3: 일별 체중, BMR, 섭취 칼로리 궤적 (고정 식단 비교군 점선 포함)
    baseline_rows = runs[betas[0]]["baseline_rows"]
    days = [row["day"] for row in baseline_rows]
    for axis, key, title, unit in [
        (axes[0, 0], "weight", "Body weight by reward_beta", "kg"),
        (axes[0, 1], "bmr", "BMR by reward_beta", "kcal/day"),
        (axes[0, 2], "intake_kcal", "Daily calorie intake by reward_beta", "kcal/day"),
    ]:
        axis.plot(
            days,
            [row[key] for row in baseline_rows],
            color="#374151",
            linestyle="--",
            linewidth=1.8,
            label="Fixed baseline",
        )
        for idx, beta in enumerate(betas):
            rl_rows = runs[beta]["rl_rows"]
            axis.plot(
                [row["day"] for row in rl_rows],
                [row[key] for row in rl_rows],
                color=palette[idx % len(palette)],
                linewidth=1.7,
                label=beta_labels[idx],
            )
        axis.set_title(title)
        axis.set_xlabel("Day")
        axis.set_ylabel(unit)
        axis.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8, ncol=2)

    # 4: 행동 분포 누적 막대그래프
    action_ax = axes[1, 0]
    x_pos = list(range(len(betas)))
    bottoms = [0] * len(betas)
    for action_id in range(config.ACTION_DIM):
        counts = [runs[b]["rl_metrics"]["action_counts"][action_id] for b in betas]
        action_ax.bar(
            x_pos,
            counts,
            bottom=bottoms,
            color=action_colors[action_id % len(action_colors)],
            label=f"{action_id}: {config.ACTION_NAMES[action_id]}",
        )
        bottoms = [b_val + c_val for b_val, c_val in zip(bottoms, counts)]
    action_ax.set_xticks(x_pos, [_format_beta(b) for b in betas])
    action_ax.set_xlabel("reward_beta")
    action_ax.set_ylabel("Days (out of 90)")
    action_ax.set_title("Single DQN action distribution")
    action_ax.legend(fontsize=8)
    action_ax.grid(axis="y", alpha=0.2)

    # 5: 지방 감량 vs 제지방 감량 비교 (Fixed baseline 포함)
    comp_ax = axes[1, 1]
    comp_labels = ["Base"] + [_format_beta(b) for b in betas]
    comp_pos = list(range(len(comp_labels)))
    fat_losses = [runs[betas[0]]["baseline_metrics"]["fat_loss"]] + [
        runs[b]["rl_metrics"]["fat_loss"] for b in betas
    ]
    lean_losses = [runs[betas[0]]["baseline_metrics"]["lean_loss"]] + [
        runs[b]["rl_metrics"]["lean_loss"] for b in betas
    ]
    comp_ax.bar([p - 0.18 for p in comp_pos], fat_losses, width=0.36, label="Fat loss", color="#059669")
    comp_ax.bar([p + 0.18 for p in comp_pos], lean_losses, width=0.36, label="Lean loss", color="#d97706")
    comp_ax.set_xticks(comp_pos, comp_labels)
    comp_ax.set_xlabel("Policy / reward_beta")
    comp_ax.set_ylabel("Loss (kg)")
    comp_ax.set_title("Body composition change (90 days)")
    comp_ax.legend(fontsize=8)
    comp_ax.grid(axis="y", alpha=0.2)

    # 6: reward_beta별 누적 보상 (Single DQN vs Fixed Baseline)
    reward_ax = axes[1, 2]
    rl_rewards = [runs[b]["rl_metrics"]["total_reward"] for b in betas]
    base_rewards = [runs[b]["baseline_metrics"]["total_reward"] for b in betas]
    reward_ax.bar([p - 0.18 for p in x_pos], base_rewards, width=0.36, label="Fixed baseline", color="#9ca3af")
    reward_ax.bar([p + 0.18 for p in x_pos], rl_rewards, width=0.36, label="Single DQN", color="#2563eb")
    reward_ax.set_xticks(x_pos, [_format_beta(b) for b in betas])
    reward_ax.set_xlabel("reward_beta")
    reward_ax.set_ylabel("Total reward (90 days)")
    reward_ax.set_title("Total reward: Single DQN vs. Fixed baseline")
    reward_ax.axhline(0.0, color="#6b7280", linewidth=0.8)
    reward_ax.legend(fontsize=8)
    reward_ax.grid(axis="y", alpha=0.2)

    figure.suptitle("Single DQN Performance Evaluation Across reward_beta", fontsize=14)
    image_path = output_dir / "reward_beta_comparison.png"
    figure.savefig(image_path, dpi=140, facecolor="white")
    figure.clear()
    return image_path


def run_reward_beta_eval(
    betas=DEFAULT_BETAS,
    *,
    episodes: int = 300,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
):
    """각 reward_beta에 대해 단일 DQN 및 비교군 실행 후 요약 JSON·비교 그래프 생성."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = {}
    summary_items = []

    for beta in betas:
        beta = float(beta)
        tag = f"beta_{_format_beta(beta)}"
        run_dir = output_dir / tag
        run_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n=== Single DQN evaluation: reward_beta={_format_beta(beta)} (episodes={episodes}) ===")
        rl_csv = run_dir / Path(config.RL_LOG_PATH).name
        base_csv = run_dir / Path(config.BASELINE_LOG_PATH).name

        env, agent = train_basic(episodes=episodes, reward_beta=beta)
        save_eval_csv(env, agent, str(rl_csv))
        rl_final_adaptation = float(env.adaptation)

        _, base_meta_path = run_baseline(
            base_csv, seed=config.SEED, reward_beta=beta, overwrite=True
        )
        base_meta = json.loads(base_meta_path.read_text(encoding="utf-8"))

        rl_rows = read_log(rl_csv)
        base_rows = read_log(base_csv)
        rl_metrics = calculate_metrics(rl_rows)
        rl_metrics["final_adaptation"] = rl_final_adaptation
        base_metrics = calculate_metrics(base_rows)
        base_metrics["final_adaptation"] = float(base_meta["summary"]["final_adaptation"])

        runs[beta] = {
            "rl_rows": rl_rows,
            "baseline_rows": base_rows,
            "rl_metrics": rl_metrics,
            "baseline_metrics": base_metrics,
        }
        summary_items.append({
            "reward_beta": beta,
            "run_dir": tag,
            "rl": rl_metrics,
            "baseline": base_metrics,
        })

    image_path = plot_reward_beta_comparison(runs, output_dir)
    summary = {
        "agent": "Single DQN (DietAgent)",
        "episodes": episodes,
        "seed": config.SEED,
        "betas": [float(b) for b in betas],
        "results": summary_items,
    }
    summary_path = output_dir / "reward_beta_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Reward Beta Summary ===")
    for item in summary_items:
        rl = item["rl"]
        base = item["baseline"]
        print(
            f"beta={_format_beta(item['reward_beta']):>4s} | "
            f"RL reward={rl['total_reward']:7.2f} (base={base['total_reward']:7.2f}) | "
            f"fat_loss={rl['fat_loss']:5.2f}kg | lean_loss={rl['lean_loss']:4.2f}kg | "
            f"final_bmr={rl['final_bmr']:6.1f} | adapt={rl['final_adaptation']:5.1f} | "
            f"actions={rl['action_counts']}"
        )
    print(f"\nComparison graph: {image_path}")
    print(f"Summary JSON: {summary_path}")
    return image_path, summary_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--betas", nargs="+", type=float, default=list(DEFAULT_BETAS))
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    run_reward_beta_eval(
        betas=args.betas,
        episodes=args.episodes,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
