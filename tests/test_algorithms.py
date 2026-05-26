from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from meta_landing.algorithms import MetaSACAgent, MetaSACConfig, SACAgent, SACConfig
from meta_landing.algorithms.replay_buffer import ReplayBuffer


def filled_buffer(obs_dim=25, action_dim=4, size=300):
    buffer = ReplayBuffer(obs_dim, action_dim, capacity=500)
    for i in range(size):
        obs = np.random.randn(obs_dim).astype(np.float32)
        action = np.tanh(np.random.randn(action_dim)).astype(np.float32)
        next_obs = obs + 0.01 * np.random.randn(obs_dim).astype(np.float32)
        buffer.add(obs, action, float(np.random.randn()), next_obs, bool(i % 17 == 0), task_id=i % 4)
    return buffer


class AlgorithmTests(unittest.TestCase):
    def test_sac_update(self):
        agent = SACAgent(25, 4, SACConfig(batch_size=32, hidden_dim=32, device="cpu"))
        losses = agent.update(filled_buffer())
        self.assertIn("actor_loss", losses)
        self.assertIn("alpha_loss", losses)
        self.assertGreater(losses["alpha"], 0.0)

    def test_sac_fixed_alpha_update(self):
        agent = SACAgent(
            25,
            4,
            SACConfig(batch_size=32, hidden_dim=32, automatic_entropy_tuning=False, device="cpu"),
        )
        losses = agent.update(filled_buffer())
        self.assertEqual(losses["alpha_loss"], 0.0)
        self.assertAlmostEqual(losses["alpha"], 0.2, places=6)

    def test_meta_sac_update(self):
        transition_dim = 25 + 4 + 1 + 25
        agent = MetaSACAgent(
            25,
            4,
            transition_dim,
            MetaSACConfig(batch_size=32, context_size=4, hidden_dim=32, latent_dim=3, device="cpu"),
        )
        losses = agent.update(filled_buffer())
        self.assertIn("kl_loss", losses)
        self.assertIn("alpha_loss", losses)
        self.assertGreater(losses["alpha"], 0.0)

    def test_adapter_meta_sac_update(self):
        transition_dim = 25 + 4 + 1 + 25
        agent = MetaSACAgent(
            25,
            4,
            transition_dim,
            MetaSACConfig(batch_size=32, context_size=4, hidden_dim=32, latent_dim=3, use_adapter=True, device="cpu"),
        )
        losses = agent.update(filled_buffer())
        self.assertIn("actor_loss", losses)
        self.assertIn("alpha_loss", losses)
        self.assertGreater(losses["alpha"], 0.0)


if __name__ == "__main__":
    unittest.main()
