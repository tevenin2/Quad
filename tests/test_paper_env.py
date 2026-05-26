from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from meta_landing.envs import PaperLandingEnv
from meta_landing.paper_config import PAPER_PARAMS


class PaperLandingEnvTests(unittest.TestCase):
    def test_reset_step_and_heuristic(self):
        env = PaperLandingEnv(task_name="test_line_mid")
        try:
            obs, info = env.reset()
            self.assertEqual(obs.shape, (9,))
            action = env.heuristic_action(obs)
            self.assertEqual(action.shape, (4,))
            obs, reward, terminated, truncated, info = env.step(action)
            self.assertEqual(obs.shape, (9,))
            self.assertTrue(np.isfinite(reward))
            self.assertFalse(terminated and truncated)
        finally:
            env.close()

    def test_extended_observation_mode_is_available(self):
        env = PaperLandingEnv(task_name="test_line_mid", observation_mode="extended")
        try:
            obs, _ = env.reset()
            self.assertEqual(obs.shape, (25,))
        finally:
            env.close()

    def test_paper_constants_are_used_for_action_scaling(self):
        env = PaperLandingEnv(task_name="test_line_mid")
        try:
            pitch, roll, yaw_rate, thrust = env._physical_action(np.array([1.0, -1.0, 1.0, 0.0]))
            self.assertAlmostEqual(pitch, PAPER_PARAMS.pitch_limit)
            self.assertAlmostEqual(roll, -PAPER_PARAMS.roll_limit)
            self.assertAlmostEqual(yaw_rate, PAPER_PARAMS.yaw_rate_limit)
            self.assertAlmostEqual(thrust, 0.5 * (PAPER_PARAMS.thrust_min + PAPER_PARAMS.thrust_max))
            self.assertTrue(np.allclose(env.close_threshold, PAPER_PARAMS.close_threshold))
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
