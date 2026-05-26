from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from meta_landing.rl import AdapterNetwork, ContextEncoder


class MetaModuleTests(unittest.TestCase):
    def test_context_encoder_shapes_and_kl(self):
        encoder = ContextEncoder(transition_dim=55, latent_dim=10)
        context = torch.randn(4, 16, 55)
        z, mean, log_std = encoder.sample(context)
        self.assertEqual(z.shape, (4, 10))
        self.assertEqual(mean.shape, (4, 10))
        self.assertEqual(log_std.shape, (4, 10))
        self.assertTrue(torch.isfinite(encoder.kl_to_unit_gaussian(mean, log_std)))

    def test_adapter_shapes(self):
        adapter = AdapterNetwork(transition_dim=55, shared_feature_dim=64, action_dim=4)
        weight, bias = adapter(torch.randn(3, 8, 55))
        self.assertEqual(weight.shape, (3, 4, 64))
        self.assertEqual(bias.shape, (3, 4))


if __name__ == "__main__":
    unittest.main()

