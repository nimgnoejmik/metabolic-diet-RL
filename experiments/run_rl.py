# experiments/run_rl.py
import argparse
import csv
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

import config
from agents.diet_agent import DietAgent
from env.diet_env import DietEnv


def train_basic(episodes: int = 300, reward_beta: float = config.REWARD_BETA):
    env = DietEnv(reward_beta=reward_beta)
    agent = DietAgent(
        state_dim=config.STATE_DIM,
        action_dim=config.ACTION_DIM,
        lr=1e-3,
        gamma=0.99,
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
                f"[Episode {ep:3d}/{episodes}] "
                f"Reward: {total_reward:7.2f} | "
                f"Avg Loss: {avg_loss:8.3f} | "
                f"Epsilon: {epsilon:.3f}"
            )

    return env, agent


def save_eval_csv(env: DietEnv, agent: DietAgent, output_path: str):
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    state, _ = env.reset(seed=config.SEED)
    done = False

    with open(output_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(config.LOG_COLUMNS)

        while not done:
            action = agent.select_action(state, epsilon=0.0)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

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


def main(argv=None):
    parser = argparse.ArgumentParser(description="단일 DQN 학습 및 평가 CSV 저장")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--beta", type=float, default=config.REWARD_BETA)
    parser.add_argument("--output", type=str, default=config.RL_LOG_PATH)
    args = parser.parse_args(argv)
    trained_env, trained_agent = train_basic(
        episodes=args.episodes, reward_beta=args.beta
    )
    save_eval_csv(trained_env, trained_agent, args.output)


if __name__ == "__main__":
    main()