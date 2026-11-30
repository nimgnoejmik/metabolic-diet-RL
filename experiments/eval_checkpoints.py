"""안정화 Double DQN(beta=10) 학습 시점별(0, 50, 150, 300ep) 행동 변화 관찰.

각 시점의 모델 파라미터(.pt)를 저장한 뒤, 저장된 가중치를 다시 불러와
90일 평가(epsilon=0.0)를 수행하고 시점별 행동·섭취 칼로리 진화 그래프를 생성한다.

실행 예:
    python -u -m experiments.eval_checkpoints
    python -u -m experiments.eval_checkpoints --plot-only
"""

import argparse
import json
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from agents.doubleDQN_agent import DoubleDQNAgent
from env.diet_env import DietEnv
from experiments.plot_results import calculate_metrics, read_log
from experiments.run_rl import save_eval_csv

DEFAULT_CHECKPOINTS = (0, 50, 150, 300)
DEFAULT_OUT_DIR = PROJECT_ROOT / config.RESULTS_DIR / "stabilized_eval" / "checkpoints"


def _eval_from_checkpoint(ckpt_path: Path, beta: float, csv_path: Path):
    env = DietEnv(reward_beta=beta)
    agent = DoubleDQNAgent(
        state_dim=config.STATE_DIM,
        action_dim=config.ACTION_DIM,
        lr=1e-3,
        gamma=0.99,
        use_double_dqn=True,
        seed=config.SEED,
    )
    state_dict = torch.load(ckpt_path, map_location=agent.device)
    agent.q_net.load_state_dict(state_dict)
    agent.q_net.eval()
    save_eval_csv(env, agent, str(csv_path))


def plot_checkpoint_progression(ckpt_runs: dict, out_dir: Path, beta: float) -> Path:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    stage_titles = {
        0: "Ep 0 (Before Training)",
        50: "Ep 50 (Early Training)",
        150: "Ep 150 (Mid Training)",
        300: "Ep 300 (Final Policy)",
    }
    action_colors = {0: "#dc2626", 1: "#f59e0b", 2: "#10b981", 3: "#2563eb"}

    fig = Figure(figsize=(15.5, 9.0), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    flat_axes = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]

    for ax, ep in zip(flat_axes, ckpt_runs.keys()):
        rows = ckpt_runs[ep]["rows"]
        m = ckpt_runs[ep]["metrics"]
        days = [r["day"] for r in rows]
        intakes = [r["intake_kcal"] for r in rows]
        actions = [r["action"] for r in rows]

        # 배경에 행동별 색상 막대(옅게) + 섭취 칼로리 계단선
        for d, a in zip(days, actions):
            ax.axvspan(d - 0.5, d + 0.5, color=action_colors[a], alpha=0.18, linewidth=0)
        ax.step(days, intakes, where="mid", color="#111827", linewidth=1.8, label="Daily intake")
        ax.axhline(config.INITIAL_TDEE + config.BASELINE_KCAL_DELTA, color="#6b7280", linestyle="--", linewidth=1.2, label="Fixed baseline (1882 kcal)")

        title = stage_titles.get(ep, f"Ep {ep}")
        ax.set_title(
            f"{title}\nReward: {m['total_reward']:+.2f} | Fat loss: {m['fat_loss']:.2f} kg | Acts [S/M/Mt/R]: {m['action_counts']}",
            fontsize=10.5,
        )
        ax.set_xlabel("Day")
        ax.set_ylabel("Calorie Intake (kcal/day)")
        ax.set_xlim(1, config.SIMULATION_DAYS)
        ax.set_ylim(1500, 2700)
        ax.grid(alpha=0.2)

    # 공통 범례용 더미 패치
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=action_colors[i], alpha=0.35, label=f"{i}: {config.ACTION_NAMES[i]}")
        for i in range(config.ACTION_DIM)
    ]
    flat_axes[0].legend(handles=handles, fontsize=8, loc="upper right", ncol=2)

    fig.suptitle(
        f"Checkpoint Behavior Evolution: Stabilized Double DQN (reward_beta={beta:g})",
        fontsize=14,
    )
    img_path = out_dir / "checkpoint_progression.png"
    fig.savefig(img_path, dpi=140, facecolor="white")
    fig.clear()
    return img_path


def run_checkpoint_eval(
    *,
    beta: float = 10.0,
    checkpoints=DEFAULT_CHECKPOINTS,
    out_dir: Path = DEFAULT_OUT_DIR,
    plot_only: bool = False,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = tuple(sorted(set(int(ep) for ep in checkpoints)))
    max_ep = max(checkpoints)

    if not plot_only:
        env = DietEnv(reward_beta=beta)
        agent = DoubleDQNAgent(
            state_dim=config.STATE_DIM,
            action_dim=config.ACTION_DIM,
            lr=1e-3,
            gamma=0.99,
            use_double_dqn=True,
            seed=config.SEED,
        )
        if 0 in checkpoints:
            ckpt_0 = out_dir / "double_dqn_ep0.pt"
            torch.save(agent.q_net.state_dict(), ckpt_0)
            _eval_from_checkpoint(ckpt_0, beta, out_dir / "eval_ep0.csv")

        epsilon = 1.0
        epsilon_min = 0.05
        epsilon_decay = 0.99

        for ep in range(1, max_ep + 1):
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
            if ep in checkpoints:
                avg_loss = sum(losses) / len(losses) if losses else 0.0
                print(
                    f"[Checkpoint Ep {ep:3d}/{max_ep}] "
                    f"Train Reward: {total_reward:7.2f} | Avg Loss: {avg_loss:6.4f} | Eps: {epsilon:.3f}"
                )
                ckpt_path = out_dir / f"double_dqn_ep{ep}.pt"
                torch.save(agent.q_net.state_dict(), ckpt_path)
                _eval_from_checkpoint(ckpt_path, beta, out_dir / f"eval_ep{ep}.csv")

    ckpt_runs = {}
    summary = {"beta": beta, "checkpoints": {}}
    for ep in checkpoints:
        rows = read_log(out_dir / f"eval_ep{ep}.csv")
        m = calculate_metrics(rows)
        ckpt_runs[ep] = {"rows": rows, "metrics": m}
        summary["checkpoints"][str(ep)] = m

    img_path = plot_checkpoint_progression(ckpt_runs, out_dir, beta)
    json_path = out_dir / "checkpoint_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== CHECKPOINT EVALUATION SUMMARY (epsilon=0.0) ===")
    for ep in checkpoints:
        m = ckpt_runs[ep]["metrics"]
        print(
            f"Ep {ep:3d} | Reward: {m['total_reward']:+7.2f} | Fat loss: {m['fat_loss']:5.2f}kg | "
            f"Final BMR: {m['final_bmr']:6.1f} | Acts: {m['action_counts']}"
        )
    print(f"\nCheckpoint graph: {img_path}")
    print(f"Checkpoint JSON: {json_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beta", type=float, default=10.0)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args(argv)
    run_checkpoint_eval(beta=args.beta, plot_only=args.plot_only)


if __name__ == "__main__":
    main()
