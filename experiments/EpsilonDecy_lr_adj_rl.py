# experiments/run_rl.py
import csv
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

import config
from agents.diet_agent import DietAgent
from env.diet_env import DietEnv


def train_basic(
    episodes: int = 300,
    lr: float = 1e-3,
    epsilon_start: float = 1.0,
    epsilon_min: float = 0.05,
    epsilon_decay: float = 0.99,
):
    env = DietEnv()
    agent = DietAgent(
        state_dim=config.STATE_DIM,
        action_dim=config.ACTION_DIM,
        lr=lr,
        gamma=0.99,
        seed=config.SEED,
    )

    epsilon = epsilon_start
    history = []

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

        avg_loss = sum(losses) / len(losses) if losses else 0.0
        history.append((ep, total_reward, avg_loss, epsilon))
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if ep % 50 == 0 or ep == 1:
            print(
                f"[Ep {ep:3d}/{episodes}] "
                f"Reward: {total_reward:7.2f} | "
                f"Avg Loss: {avg_loss:8.3f} | "
                f"Epsilon: {epsilon:.3f}"
            )

    return env, agent, history


def save_eval_csv(env: DietEnv, agent: DietAgent, output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    state, _ = env.reset(seed=config.SEED)
    done = False
    eval_total_reward = 0.0
    action_counts = {i: 0 for i in range(config.ACTION_DIM)}

    with open(output_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(config.LOG_COLUMNS)

        while not done:
            action = agent.select_action(state, epsilon=0.0)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            eval_total_reward += reward
            if action in action_counts:
                action_counts[action] += 1

            day = info.get("day", config.SIMULATION_DAYS - int(next_state[4]))
            weight = info.get("weight", float(next_state[0]))
            lean_mass = info.get("lean_mass", float(next_state[1]))
            bmr = info.get("bmr", float(next_state[2]))
            tdee = info.get("tdee", bmr * config.ACTIVITY_FACTOR)
            intake_kcal = info.get("intake_kcal", float(next_state[3]))

            row_map = {
                "day": int(day),
                "weight": round(float(weight), 2),
                "lean_mass": round(float(lean_mass), 2),
                "bmr": round(float(bmr), 1),
                "tdee": round(float(tdee), 1),
                "intake_kcal": round(float(intake_kcal), 1),
                "action": int(action),
                "reward": round(float(reward), 3),
            }
            writer.writerow([row_map[col] for col in config.LOG_COLUMNS])
            state = next_state

    print(f"CSV 저장 완료: {output_path}")
    return eval_total_reward, action_counts


def run_hyperparam_experiments(episodes: int = 300):
    experiments = [
        # 기준선
        {"name": "base_lr1e-3_dec0.990", "lr": 1e-3, "epsilon_decay": 0.990},
        # 탐험을 더 오래 유지
        {"name": "slow_dec_lr1e-3_dec0.995", "lr": 1e-3, "epsilon_decay": 0.995},
        # 탐험을 빨리 줄임
        {"name": "fast_dec_lr1e-3_dec0.975", "lr": 1e-3, "epsilon_decay": 0.975},
        # 학습률 낮춤 (진동 완화 확인)
        {"name": "low_lr_lr3e-4_dec0.992", "lr": 3e-4, "epsilon_decay": 0.992},
        # 학습률 높임 (빠른 반영 vs 불안정 확인)
        {"name": "high_lr_lr3e-3_dec0.992", "lr": 3e-3, "epsilon_decay": 0.992},
    ]

    output_dir = os.path.dirname(config.RL_LOG_PATH) or "results"
    os.makedirs(output_dir, exist_ok=True)
    summary_rows = []

    for exp in experiments:
        print("\n" + "=" * 60)
        print(f"실험 시작: {exp['name']} | lr={exp['lr']}, decay={exp['epsilon_decay']}")
        print("=" * 60)

        env, agent, history = train_basic(
            episodes=episodes,
            lr=exp["lr"],
            epsilon_decay=exp["epsilon_decay"],
        )

        csv_path = os.path.join(output_dir, f"rl_{exp['name']}.csv")
        eval_reward, action_counts = save_eval_csv(env, agent, csv_path)

        last_50_reward = sum(item[1] for item in history[-50:]) / min(50, len(history))
        last_50_loss = sum(item[2] for item in history[-50:]) / min(50, len(history))

        summary_rows.append({
            "name": exp["name"],
            "last50_reward": last_50_reward,
            "last50_loss": last_50_loss,
            "eval_reward": eval_reward,
            "actions": action_counts,
        })

    print("\n" + "=" * 60)
    print("실험 요약 비교")
    print("=" * 60)
    for row in summary_rows:
        print(
            f"- {row['name']:28s} | "
            f"최근50ep평균보상: {row['last50_reward']:7.2f} | "
            f"최근50ep평균손실: {row['last50_loss']:8.3f} | "
            f"평가보상: {row['eval_reward']:7.2f} | "
            f"행동분포: {row['actions']}"
        )


if __name__ == "__main__":
    run_hyperparam_experiments(episodes=300)