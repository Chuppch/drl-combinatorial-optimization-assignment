"""Focused verification for task 2 inference tabu-list fix."""

import unittest

import torch

from options import get_opts
from utils_MWVC.function import get_inference_taboo_mask


class Task2TabooFixTest(unittest.TestCase):
    def test_option_defaults_to_legacy_and_accepts_fixed_mode(self):
        legacy = get_opts(["--no_cuda"])
        fixed = get_opts(["--no_cuda", "--taboo_fix", "1"])

        self.assertEqual(legacy.taboo_fix, 0)
        self.assertEqual(fixed.taboo_fix, 1)

    def test_fixed_mode_detects_new_node_despite_dataset_alias(self):
        previous_ans = torch.tensor([[True, False, True, False]])
        dataset_ans = previous_ans.clone()
        ans = dataset_ans  # Reproduce the alias used by the inference path.

        ans[0, 0] = False
        ans[0, 1] = True

        legacy_mask = get_inference_taboo_mask(
            ans, dataset_ans, None, taboo_fix=False
        )
        fixed_mask = get_inference_taboo_mask(
            ans, dataset_ans, previous_ans, taboo_fix=True
        )

        self.assertFalse(legacy_mask.any())
        self.assertTrue(torch.equal(
            fixed_mask,
            torch.tensor([[False, True, False, False]]),
        ))

    def test_fixed_mask_only_contains_newly_added_nodes(self):
        before = torch.tensor([
            [True, False, True],
            [False, True, False],
        ])
        after = torch.tensor([
            [False, True, True],
            [True, True, False],
        ])

        fixed_mask = get_inference_taboo_mask(
            after, after, before, taboo_fix=True
        )

        self.assertTrue(torch.equal(
            fixed_mask,
            torch.tensor([
                [False, True, False],
                [True, False, False],
            ]),
        ))


if __name__ == "__main__":
    unittest.main(verbosity=2)
