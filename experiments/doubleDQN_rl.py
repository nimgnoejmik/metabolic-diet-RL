# experiments/doubleDQN_rl.py
import csv
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

import config
from agents.doubleDQN_agent import DoubleDQNAgent
from env.diet_env import DietEnv


def train_agent(episodes: int = 400, use_double_dqn: bool = True):
    env = DietEnv()
    agent = DoubleDQNAgent(
        state_dim=config.STATE_DIM,
        action_dim=config.ACTION_DIM,
        lr=1e-3,
        gamma=0.99,
        use_double_dqn=use_double_dqn,
        seed=config.SEED,
    )

    epsilon = 1.0
    epsilon_end = 0.05
    epsilon_decay = 0.992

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

        epsilon = max(epsilon_end, epsilon * epsilon_decay)

        if ep % 50 == 0 or ep == 1:
            avg_loss = sum(losses) / len(losses) if losses else 0.0
            mode_name = "Double DQN" if use_double_dqn else "DQN"
            print(
                f"[{mode_name} | Ep {ep:3d}/{episodes}] "
                f"Reward: {total_reward:7.2f} | "
                f"Avg Loss: {avg_loss:8.3f} | "
                f"Eps: {epsilon:.3f}"
            )

    return env, agent


def save_eval_log(env, agent, output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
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

            writer.writerow([
                day,
                round(float(weight), 2),
                round(float(lean_mass), 2),
                round(float(bmr), 1),
                round(float(tdee), 1),
                round(float(intake_kcal), 1),
                int(action),
                round(float(reward), 3),
            ])

            state = next_state

    print(f"로그 저장 완료: {output_path}")


if __name__ == "__main__":
    trained_env, trained_agent = train_agent(episodes=400, use_double_dqn=True)
    output_path = os.path.join(config.RESULTS_DIR, "doubleDQN_log.csv")
    save_eval_log(trained_env, trained_agent, output_path)