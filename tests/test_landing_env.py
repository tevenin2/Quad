from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from meta_landing.envs import DroneLandingEnv


class DroneLandingEnvTests(unittest.TestCase):
    def test_reset_and_step_shapes(self):
        env = DroneLandingEnv(task_name="train_line_slow")
        try:
            obs, info = env.reset()
            self.assertEqual(obs.shape, (25,))
            self.assertEqual(info["task_name"], "train_line_slow")

            obs, reward, terminated, truncated, info = env.step(np.zeros(4, dtype=np.float32))
            self.assertEqual(obs.shape, (25,))
            self.assertTrue(np.isfinite(reward))
            self.assertFalse(terminated and truncated)
            self.assertIn("distance", info)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()

