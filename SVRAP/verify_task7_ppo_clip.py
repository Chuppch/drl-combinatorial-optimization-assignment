"""Focused verification for Task 7 node-wise PPO clipping."""

import unittest

import torch

from svrap_solver import (
    SVRAPConfig,
    SVRAPNetwork,
    build_topk_route_actions,
    nodewise_ppo_loss,
)


class NodewisePpoClipTests(unittest.TestCase):
    def test_unit_ratio_matches_reinforce_surrogate(self):
        old_log_probs = torch.log(torch.tensor([[0.2, 0.4, 0.8]]))
        loss, ratio, clip_fraction = nodewise_ppo_loss(
            old_log_probs, old_log_probs, advantage=2.0, clip_eps=0.2
        )

        self.assertTrue(torch.equal(ratio, torch.ones_like(ratio)))
        self.assertAlmostEqual(loss.item(), -2.0, places=6)
        self.assertEqual(clip_fraction.item(), 0.0)

    def test_positive_and_negative_advantages_clip_correct_ratio_sides(self):
        old = torch.zeros((1, 1))

        positive_loss, _, _ = nodewise_ppo_loss(
            torch.log(torch.tensor([[2.0]])), old, advantage=1.0, clip_eps=0.2
        )
        negative_loss, _, _ = nodewise_ppo_loss(
            torch.log(torch.tensor([[0.5]])), old, advantage=-1.0, clip_eps=0.2
        )

        self.assertAlmostEqual(positive_loss.item(), -1.2, places=6)
        self.assertAlmostEqual(negative_loss.item(), 0.8, places=6)

    def test_ratios_are_computed_and_clipped_per_node(self):
        old = torch.zeros((1, 4))
        new = torch.log(torch.tensor([[0.5, 0.9, 1.1, 2.0]]))

        loss, ratio, clip_fraction = nodewise_ppo_loss(
            new, old, advantage=1.0, clip_eps=0.2
        )

        self.assertEqual(ratio.shape, (1, 4))
        self.assertTrue(torch.allclose(
            ratio, torch.tensor([[0.5, 0.9, 1.1, 2.0]])
        ))
        self.assertAlmostEqual(loss.item(), -0.925, places=6)
        self.assertAlmostEqual(clip_fraction.item(), 0.5, places=6)

    def test_topk_baseline_is_preserved_without_a_critic(self):
        probs = torch.tensor([[
            [0.8, 0.1, 0.1],
            [0.1, 0.7, 0.2],
            [0.2, 0.6, 0.2],
            [0.7, 0.2, 0.1],
            [0.3, 0.5, 0.2],
        ]])

        actions = build_topk_route_actions(probs, route_ratio=0.4)
        model = SVRAPNetwork(n_nodes=5)

        self.assertEqual(actions.tolist(), [[0, 1, 1, 0, 0]])
        self.assertEqual(SVRAPConfig.TOP_K_ROUTE_RATIO, 0.2)
        self.assertFalse(any('critic' in name.lower() for name, _ in model.named_modules()))

    def test_ppo_configuration_enables_multiple_clipped_updates(self):
        self.assertGreater(SVRAPConfig.PPO_CLIP_EPS, 0)
        self.assertGreaterEqual(SVRAPConfig.PPO_UPDATE_EPOCHS, 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
