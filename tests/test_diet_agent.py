import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import config
from agents.diet_agent import DQNAgent, DQNSettings, ReplayBuffer
from env.diet_env import DietEnv
from experiments.run_rl import evaluate_policies, main


class DQNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def settings(self):
        return DQNSettings(batch_size=4, buffer_size=20, learning_starts=4,
                           target_update_interval=2, epsilon_decay_steps=10)

    def test_terminal_targets_and_target_gradients(self):
        agent = DQNAgent(self.settings())
        for p in agent.target.parameters():
            p.data.zero_()
        agent.target.layers[-1].bias.data.fill_(10)
        result = agent.td_targets(torch.tensor([2., 2.]), torch.zeros((2, 5)), torch.tensor([1., 0.]))
        torch.testing.assert_close(result, torch.tensor([2., 11.9]))
        self.assertFalse(result.requires_grad)
        self.assertTrue(all(not p.requires_grad for p in agent.target.parameters()))

    def test_replay_copies_and_evicts(self):
        replay = ReplayBuffer(2, 42)
        state = np.ones(5, dtype=np.float32)
        replay.add(state, 0, 1, state, False)
        state[:] = 9
        np.testing.assert_array_equal(replay.states[0], np.ones(5))
        replay.add(state, 1, 2, state, False)
        replay.add(state, 2, 3, state, True)
        self.assertEqual(len(replay), 2)
        self.assertEqual(set(replay.rewards), {2, 3})

    def test_learning_target_sync_and_snapshot(self):
        agent = DQNAgent(self.settings())
        env = DietEnv()
        obs, _ = env.reset()
        before = [p.detach().clone() for p in agent.online.parameters()]
        for i in range(5):
            next_obs, reward, term, _, _ = env.step(0)
            agent.observe(obs, 0, reward, next_obs, term)
            loss = agent.learn()
            if i < 3:
                self.assertIsNone(loss)
            else:
                self.assertTrue(np.isfinite(loss))
            obs = next_obs
        self.assertEqual(agent.updates, 2)
        self.assertTrue(any(not torch.equal(p, b) for p, b in zip(agent.online.parameters(), before)))
        for p, target in zip(agent.online.parameters(), agent.target.parameters()):
            torch.testing.assert_close(p, target)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            agent.save(path, metadata={'beta': 1.0})
            loaded, metadata = DQNAgent.load(path)
            self.assertEqual(metadata['beta'], 1)
            self.assertEqual(agent.select_action(obs, explore=False), loaded.select_action(obs, explore=False))
            torch.testing.assert_close(agent.online(torch.ones(1, 5)), loaded.online(torch.ones(1, 5)))

    def test_evaluation_does_not_train_and_writes_contract(self):
        agent = DQNAgent(self.settings())
        before = [p.detach().clone() for p in agent.online.parameters()]
        with tempfile.TemporaryDirectory() as directory:
            report = evaluate_policies(agent, Path(directory), beta=1, seed=42, gamma=.99)
            with (Path(directory) / 'rl_log.csv').open() as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, config.LOG_COLUMNS)
                self.assertEqual(len(list(reader)), 90)
            self.assertEqual(len(report), 6)
        self.assertEqual((agent.env_steps, agent.updates, len(agent.replay)), (0, 0, 0))
        for p, b in zip(agent.online.parameters(), before):
            torch.testing.assert_close(p, b)

    def test_seed_reproducibility_and_epsilon(self):
        first = DQNAgent(self.settings(), seed=7)
        second = DQNAgent(self.settings(), seed=7)
        obs, _ = DietEnv().reset()
        self.assertEqual([first.select_action(obs) for _ in range(20)],
                         [second.select_action(obs) for _ in range(20)])
        np.testing.assert_allclose(first.normalize(obs), np.ones(5))
        first.env_steps = 10
        self.assertAlmostEqual(first.epsilon, .05)
        first.env_steps = 100
        self.assertAlmostEqual(first.epsilon, .05)

    def test_training_and_eval_only_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'train'
            main(['--episodes', '2', '--learning-starts', '8', '--batch-size', '8',
                  '--buffer-size', '200', '--output-dir', str(output), '--save-every', '1'])
            self.assertTrue((output / 'latest_model.pt').exists())
            main(['--eval-only', str(output / 'final_model.pt'),
                  '--output-dir', str(Path(directory) / 'evaluation')])
            self.assertEqual((output / 'rl_log.csv').read_bytes(),
                             (Path(directory) / 'evaluation/rl_log.csv').read_bytes())
            with self.assertRaises(FileExistsError):
                main(['--episodes', '1', '--output-dir', str(output)])


if __name__ == '__main__':
    unittest.main()
