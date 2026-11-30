import csv
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

import config
from env.diet_env import FixedDietEnv


def run_fixed(beta: float):
    out_dir = os.path.dirname(config.RL_LOG_PATH) or "results"
    os.makedirs(out_dir, exist_ok=True)
    beta_tag = str(int(beta)) if float(beta).is_integer() else str(beta)
    out_path = os.path.join(out_dir, f"fixed_beta{beta_tag}.csv")

    env = FixedDietEnv(reward_beta=beta)
    state, _ = env.reset(seed=config.SEED)
    done = False
    total_reward = 0.0
    final_weight = 0.0

    with open(out_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(config.LOG_COLUMNS)

        while not done:
            next_state, reward, terminated, truncated, info = env.step(1)
            done = terminated or truncated
            total_reward += reward
            final_weight = float(info.get("weight", next_state[0]))

            row_map = {
                "day": int(info.get("day", config.SIMULATION_DAYS - int(next_state[4]))),
                "weight": round(float(info.get("weight", next_state[0])), 2),
                "lean_mass": round(float(info.get("lean_mass", next_state[1])), 2),
                "bmr": round(float(info.get("bmr", next_state[2])), 1),
                "tdee": round(float(info.get("tdee", float(info.get("bmr", next_state[2])) * config.ACTIVITY_FACTOR)), 1),
                "intake_kcal": round(float(info.get("intake_kcal", next_state[3])), 1),
                "action": 1,
                "reward": round(float(reward), 3),
            }
            writer.writerow([row_map[col] for col in config.LOG_COLUMNS])
            state = next_state

    print(f"beta={beta:4.1f} | fixed      | 평가보상: {total_reward:7.2f} | 종료체중: {final_weight:5.2f}kg | 행동분포: {{1: {config.SIMULATION_DAYS}}}")


if __name__ == "__main__":
    for b in (1.0, 5.0, 10.0):
        run_fixed(b)