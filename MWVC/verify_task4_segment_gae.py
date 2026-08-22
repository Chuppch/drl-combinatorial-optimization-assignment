"""Focused verification for Task 4 segmented GAE."""

import unittest

import torch

from options import get_opts
from train import compute_gae_advantages


class SegmentGaeTests(unittest.TestCase):
    def setUp(self):
        self.rewards = [torch.tensor([0.0]) for _ in range(4)]
        self.values = [
            torch.tensor([0.0]),
            torch.tensor([0.0]),
            torch.tensor([10.0]),
            torch.tensor([0.0]),
            torch.tensor([0.0]),
        ]
        self.segment_ends = [1, 3]

    def test_option_defaults_to_legacy_and_accepts_segmented_mode(self):
        legacy = get_opts(['--no_cuda'])
        segmented = get_opts(['--no_cuda', '--segment_gae', '1'])

        self.assertEqual(legacy.segment_gae, 0)
        self.assertEqual(segmented.segment_gae, 1)

    def test_disabled_mode_preserves_cross_segment_trace(self):
        baseline = compute_gae_advantages(
            self.rewards, self.values, 1.0, 1.0
        )
        disabled = compute_gae_advantages(
            self.rewards,
            self.values,
            1.0,
            1.0,
            segment_ends=self.segment_ends,
            segment_gae=False,
        )

        self.assertTrue(all(
            torch.equal(actual, expected)
            for actual, expected in zip(disabled, baseline)
        ))
        self.assertEqual([item.item() for item in disabled], [0.0, 0.0, -10.0, 0.0])

    def test_boundary_drops_lambda_trace_but_keeps_next_value_in_delta(self):
        segmented = compute_gae_advantages(
            self.rewards,
            self.values,
            1.0,
            1.0,
            segment_ends=self.segment_ends,
            segment_gae=True,
        )

        # At t=1, delta includes V(s_2)=10 while A(t+1)=-10 is blocked.
        self.assertEqual([item.item() for item in segmented], [10.0, 10.0, -10.0, 0.0])
        boundary_delta = (
            self.rewards[1] + self.values[2] - self.values[1]
        )
        self.assertTrue(torch.equal(segmented[1], boundary_delta))


if __name__ == '__main__':
    unittest.main(verbosity=2)
