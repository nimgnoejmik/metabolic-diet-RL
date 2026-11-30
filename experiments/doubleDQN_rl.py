import csv
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

import config
from agents.diet_agent import DoubleDQNAgent
from env.diet_env import DietEnv


def run_double_dqn(beta: float, episodes: int = 300, lr: float = 1e-3, epsilon_decay: float = 0.99):
    out_dir = os.path.dirname(config.RL_LOG_PATH) or "results"
    os.makedirs(out_dir, exist_ok=True)
    beta_tag = str(int(beta)) if float(beta).is_integer() else str(beta)
    out_path = os.path.join(out_dir, f"double_dqn_beta{beta_tag}.csv")

    env = DietEnv(reward_beta=beta)
    agent = DoubleDQNAgent(state_dim=config.STATE_DIM, action_dim=config.ACTION_DIM, lr=lr, seed=config.SEED)

    epsilon = 1.0
    history = []

    for ep in range(1, episodes + 1):
        state, _ = env.reset(seed=config.SEED + ep)
        ep_reward = 0.0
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
            ep_reward += reward

        history.append((ep_reward, sum(losses) / len(losses) if losses else 0.0))
        epsilon = max(0.05, epsilon * epsilon_decay)

    state, _ = env.reset(seed=config.SEED)
    done = False
    eval_reward = 0.0
    final_weight = 0.0
    action_counts = {i: 0 for i in range(config.ACTION_DIM)}

    with open(out_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(config.LOG_COLUMNS)

        while not done:
            action = agent.select_action(state, epsilon=0.0)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            eval_reward += reward
            action_counts[action] = action_counts.get(action, 0) + 1
            final_weight = float(info.get("weight", next_state[0]))

            row_map = {
                "day": int(info.get("day", config.SIMULATION_DAYS - int(next_state[4]))),
                "weight": round(float(info.get("weight", next_state[0])), 2),
                "lean_mass": round(float(info.get("lean_mass", next_state[1])), 2),
                "bmr": round(float(info.get("bmr", next_state[2])), 1),
                "tdee": round(float(info.get("tdee", float(info.get("bmr", next_state[2])) * config.ACTIVITY_FACTOR)), 1),
                "intake_kcal": round(float(info.get("intake_kcal", next_state[3])), 1),
                "action": int(action),
                "reward": round(float(reward), 3),
            }
            writer.writerow([row_map[col] for col in config.LOG_COLUMNS])
            state = next_state

    r50 = sum(x[0] for x in history[-50:]) / min(50, len(history))
    l50 = sum(x[1] for x in history[-50:]) / min(50, len(history))
    print(f"beta={beta:4.1f} | double_dqn | 최근50ep보상: {r50:7.2f} | 최근50ep손실: {l50:8.3f} | 평가보상: {eval_reward:7.2f} | 종료체중: {final_weight:5.2f}kg | 행동분포: {action_counts}")


if __name__ == "__main__":
    for b in (1.0, 5.0, 10.0):
        run_double_dqn(b)