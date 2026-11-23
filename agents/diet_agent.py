"""Vanilla DQN: fixed input scaling, replay, hard target updates, Huber loss."""
from dataclasses import asdict, dataclass
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

import config


@dataclass(frozen=True)
class DQNSettings:
    hidden_dim: int = config.DQN_HIDDEN_DIM
    learning_rate: float = config.DQN_LEARNING_RATE
    gamma: float = config.DQN_GAMMA
    batch_size: int = config.DQN_BATCH_SIZE
    buffer_size: int = config.DQN_BUFFER_SIZE
    learning_starts: int = config.DQN_LEARNING_STARTS
    train_frequency: int = config.DQN_TRAIN_FREQUENCY
    target_update_interval: int = config.DQN_TARGET_UPDATE_INTERVAL
    epsilon_start: float = config.DQN_EPSILON_START
    epsilon_end: float = config.DQN_EPSILON_END
    epsilon_decay_steps: int = config.DQN_EPSILON_DECAY_STEPS
    grad_clip: float = config.DQN_GRAD_CLIP

    def __post_init__(self):
        for name in ('hidden_dim', 'batch_size', 'buffer_size', 'train_frequency',
                     'target_update_interval', 'epsilon_decay_steps'):
            value = getattr(self, name)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f'{name} must be a positive integer')
        if self.buffer_size < self.batch_size or self.learning_starts < 0:
            raise ValueError('buffer_size >= batch_size and learning_starts >= 0 required')
        if not 0 <= self.gamma <= 1:
            raise ValueError('gamma must be in [0, 1]')
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError('require 0 <= epsilon_end <= epsilon_start <= 1')
        if not all(np.isfinite(v) and v > 0 for v in (self.learning_rate, self.grad_clip)):
            raise ValueError('learning_rate and grad_clip must be positive and finite')


class QNetwork(nn.Module):
    def __init__(self, hidden_dim=config.DQN_HIDDEN_DIM):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(config.STATE_DIM, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, config.ACTION_DIM),
        )

    def forward(self, state):
        return self.layers(state)


class ReplayBuffer:
    def __init__(self, capacity, seed):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.states = np.empty((capacity, config.STATE_DIM), dtype=np.float32)
        self.next_states = np.empty_like(self.states)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminated = np.empty(capacity, dtype=np.float32)
        self.position = self.size = 0

    def __len__(self):
        return self.size

    def add(self, state, action, reward, next_state, terminated):
        i = self.position
        self.states[i], self.next_states[i] = state, next_state
        self.actions[i], self.rewards[i], self.terminated[i] = action, reward, terminated
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device):
        ids = self.rng.choice(self.size, size=batch_size, replace=False)
        return tuple(torch.as_tensor(a[ids], device=device) for a in
                     (self.states, self.actions, self.rewards, self.next_states, self.terminated))


class DQNAgent:
    def __init__(self, settings=None, *, seed=config.SEED, device='cpu', obs_scale=None):
        self.settings = settings or DQNSettings()
        self.seed = seed
        self.device = torch.device(device)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.rng = np.random.default_rng(seed)
        self.obs_scale = np.array(config.DQN_OBS_SCALE if obs_scale is None else obs_scale,
                                  dtype=np.float32)
        if (self.obs_scale.shape != (config.STATE_DIM,) or
                not np.all(np.isfinite(self.obs_scale)) or np.any(self.obs_scale <= 0)):
            raise ValueError('obs_scale must contain five positive finite values')
        self.online = QNetwork(self.settings.hidden_dim).to(self.device)
        self.target = QNetwork(self.settings.hidden_dim).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=self.settings.learning_rate)
        self.replay = ReplayBuffer(self.settings.buffer_size, seed)
        self.env_steps = self.updates = 0

    def normalize(self, observation):
        return np.asarray(observation, dtype=np.float32) / self.obs_scale

    @property
    def epsilon(self):
        s = self.settings
        fraction = min(1.0, self.env_steps / s.epsilon_decay_steps)
        return s.epsilon_start + fraction * (s.epsilon_end - s.epsilon_start)

    def select_action(self, observation, *, explore=True):
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(config.ACTION_DIM))
        with torch.no_grad():
            state = torch.as_tensor(self.normalize(observation), device=self.device).unsqueeze(0)
            return int(self.online(state).argmax(dim=1).item())

    def observe(self, state, action, reward, next_state, terminated):
        # Truncation ends a rollout but does not suppress bootstrapping.
        self.replay.add(self.normalize(state), action, reward,
                        self.normalize(next_state), terminated)
        self.env_steps += 1

    def td_targets(self, rewards, next_states, terminated):
        with torch.no_grad():
            next_values = self.target(next_states).max(dim=1).values
            return rewards + self.settings.gamma * (1.0 - terminated) * next_values

    def learn(self):
        s = self.settings
        if (len(self.replay) < s.batch_size or self.env_steps < s.learning_starts or
                self.env_steps % s.train_frequency != 0):
            return None
        states, actions, rewards, next_states, terminated = self.replay.sample(s.batch_size, self.device)
        predicted = self.online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        expected = self.td_targets(rewards, next_states, terminated)
        loss = nn.functional.smooth_l1_loss(predicted, expected)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite DQN loss')
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), s.grad_clip, error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        if self.updates % s.target_update_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save(self, path, *, metadata=None):
        """Evaluation snapshot, not a resumable training/replay checkpoint."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'format_version': 1, 'settings': asdict(self.settings), 'seed': self.seed,
            'obs_scale': self.obs_scale.tolist(), 'online': self.online.state_dict(),
            'env_steps': self.env_steps, 'updates': self.updates, 'metadata': metadata or {},
        }
        temporary = path.with_suffix(path.suffix + '.tmp')
        torch.save(payload, temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path, *, device='cpu'):
        payload = torch.load(path, map_location=device, weights_only=True)
        if payload['format_version'] != 1:
            raise ValueError('Unsupported model snapshot version')
        agent = cls(DQNSettings(**payload['settings']), seed=payload['seed'],
                    device=device, obs_scale=payload['obs_scale'])
        agent.online.load_state_dict(payload['online'])
        agent.target.load_state_dict(payload['online'])
        agent.online.eval()
        agent.env_steps, agent.updates = payload['env_steps'], payload['updates']
        return agent, payload['metadata']
