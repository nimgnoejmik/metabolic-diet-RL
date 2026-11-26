# experiments/run_rl.py
import csv
import os
import sys
import numpy as np

# 루트 폴더의 config, envs, agents를 불러오기 위한 경로 설정
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

import config
from agents.dummy_agent import DQNAgent

# [병렬 작업용] 실제 환경 완성 전까지는 DummyDietEnv 사용
# 팀원 A의 diet_env.py가 합쳐지면 아래 두 줄을 주석 해제하고 DummyDietEnv 줄을 주석 처리하세요.
from env.dummy_env import DummyDietEnv as DietEnv
# from envs.diet_env import DietEnv


def train_agent(episodes: int = 300):
    env = DietEnv()
    agent = DQNAgent(
        state_dim=config.STATE_DIM,
        action_dim=config.ACTION_DIM,
        lr=1e-3,
        gamma=0.99,
        seed=config.SEED,
    )

    epsilon_start = 1.0
    epsilon_end = 0.05
    epsilon_decay = 0.99

    for ep in range(1, episodes + 1):
        state, _ = env.reset(seed=config.SEED + ep)
        total_reward = 0.0
        done = False

        while not done:
            action = agent.select_action(state, epsilon=epsilon_start)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.store_transition(state, action, reward, next_state, done)
            agent.train_step()

            state = next_state
            total_reward += reward

        epsilon_start = max(epsilon_end, epsilon_start * epsilon_decay)

        if ep % 50 == 0 or ep == 1:
            print(
                f"[Episode {ep:3d}/{episodes}] "
                f"Total Reward: {total_reward:7.2f} | "
                f"Epsilon: {epsilon_start:.3f}"
            )

    return env, agent


def save_eval_log(env, agent, output_path: str):
    """학습된 정책(epsilon=0)으로 90일 시뮬레이션 1회를 실행해 CSV로 저장."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    state, _ = env.reset(seed=config.SEED)
    done = False

    with open(output_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(config.LOG_COLUMNS)

        while not done:
            # 평가 시에는 무작위 탐색 없이(epsilon=0.0) 학습된 최적 행동 선택
            action = agent.select_action(state, epsilon=0.0)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # info에 값이 없을 경우를 대비한 기본값 보완
            day = info.get("day", int(config.SIMULATION_DAYS - next_state[4]))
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

    print(f"평가 로그 저장 완료: {output_path}")


if __name__ == "__main__":
    trained_env, trained_agent = train_agent(episodes=300)
    save_eval_log(trained_env, trained_agent, config.RL_LOG_PATH)
