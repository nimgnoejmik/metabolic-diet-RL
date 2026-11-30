# agents/doubleDQN_agent.py
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import config


def _default_state_scale(state_dim: int) -> np.ndarray:
    if state_dim == config.STATE_DIM:
        return np.array(
            [
                config.INIT_WEIGHT,
                config.INIT_LEAN_MASS,
                config.INIT_BMR,
                config.INITIAL_TDEE,
                float(config.SIMULATION_DAYS),
            ],
            dtype=np.float32,
        )
    return np.ones(state_dim, dtype=np.float32)


class QNetwork(nn.Module):
    """상태를 입력받아 각 행동의 기대 가치를 출력하는 신경망."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """과거 경험을 저장하고 무작위로 꺼내 쓰는 버퍼."""

    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class DoubleDQNAgent:
    """과대평가를 줄이기 위해 행동 선택과 가치 평가를 분리한 Double DQN 에이전트."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.99,
        buffer_capacity: int = 10000,
        batch_size: int = 64,
        target_sync_freq: int = 200,
        tau: float = None,
        max_grad_norm: float = 10.0,
        state_scale: np.ndarray = None,
        use_double_dqn: bool = True,
        seed: int = 42,
    ):
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_sync_freq = target_sync_freq
        self.tau = tau
        self.max_grad_norm = max_grad_norm
        self.use_double_dqn = use_double_dqn
        self.step_count = 0

        scale = _default_state_scale(state_dim) if state_scale is None else np.asarray(state_scale, dtype=np.float32)
        self.state_scale = np.where(scale > 0, scale, 1.0).astype(np.float32)

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.q_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.memory = ReplayBuffer(capacity=buffer_capacity)

    def _normalize_state(self, state: np.ndarray) -> np.ndarray:
        return np.asarray(state, dtype=np.float32) / self.state_scale

    def select_action(self, state: np.ndarray, epsilon: float) -> int:
        if random.random() < epsilon:
            return random.randrange(self.action_dim)

        norm_state = self._normalize_state(state)
        state_tensor = torch.as_tensor(
            norm_state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_net(state_tensor)
        return int(torch.argmax(q_values, dim=1).item())

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        self.memory.push(state, action, reward, next_state, done)

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.memory.sample(
            self.batch_size
        )

        states_t = torch.as_tensor(states / self.state_scale, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states_t = torch.as_tensor(next_states / self.state_scale, dtype=torch.float32, device=self.device)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        current_q = self.q_net(states_t).gather(1, actions_t)

        with torch.no_grad():
            if self.use_double_dqn:
                # 1. 현재 신경망으로 다음 상태에서 가장 좋은 행동 선택
                next_actions = self.q_net(next_states_t).argmax(dim=1, keepdim=True)
                # 2. 타깃 신경망으로 해당 행동의 가치 평가
                next_q = self.target_net(next_states_t).gather(1, next_actions)
            else:
                # 일반 DQN 방식 비교용
                next_q = self.target_net(next_states_t).max(dim=1, keepdim=True)[0]

            target_q = rewards_t + self.gamma * next_q * (1.0 - dones_t)

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), self.max_grad_norm)
        self.optimizer.step()

        self.step_count += 1
        if self.tau is not None:
            with torch.no_grad():
                for target_p, local_p in zip(self.target_net.parameters(), self.q_net.parameters()):
                    target_p.data.mul_(1.0 - self.tau).add_(local_p.data, alpha=self.tau)
        elif self.step_count % self.target_sync_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        return float(loss.item())