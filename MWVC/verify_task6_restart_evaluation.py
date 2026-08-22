"""Focused verification for Task 6 restart sampling evaluation."""

import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from options import get_opts
from utils_MWVC.function import data_restart, validate_restart


def make_dataset():
    return {
        'graphs_matrix': torch.zeros((2, 3, 3), dtype=torch.bool),
        'w': torch.ones((2, 3)),
        'e': (torch.tensor([], dtype=torch.long),) * 3,
    }


class RestartEvaluationTests(unittest.TestCase):
    def test_options_match_64_by_64_evaluation_defaults(self):
        defaults = get_opts(['--no_cuda'])
        custom = get_opts([
            '--no_cuda', '--restart_num', '8', '--sample_batch', '3',
            '--eval_seed', '99',
        ])

        self.assertEqual((defaults.restart_num, defaults.sample_batch), (64, 64))
        self.assertEqual(
            (custom.restart_num, custom.sample_batch, custom.eval_seed),
            (8, 3, 99),
        )

    def test_data_restart_repeats_tensors_and_ignores_edge_tuple(self):
        dataset = make_dataset()
        dataset['w'][1] = 2

        restarted = data_restart(dataset, 3)

        self.assertEqual(restarted['graphs_matrix'].shape, (6, 3, 3))
        self.assertEqual(restarted['w'][:, 0].tolist(), [1, 2, 1, 2, 1, 2])
        self.assertNotIn('e', restarted)

    def test_restart_batches_select_matching_best_solutions(self):
        dataset = make_dataset()
        opts = SimpleNamespace(restart_num=3, sample_batch=2, eval_seed=7)
        calls = [
            (
                torch.tensor([5.0, 9.0, 3.0, 10.0]),
                torch.tensor([
                    [False, False, False],
                    [False, False, True],
                    [False, True, False],
                    [False, True, True],
                ]),
            ),
            (
                torch.tensor([4.0, 2.0]),
                torch.tensor([
                    [True, False, False],
                    [True, False, True],
                ]),
            ),
        ]

        def fake_validate(models, restarted, options, deterministic):
            scores, answers = calls.pop(0)
            restarted['bast_ans'] = answers
            self.assertFalse(deterministic)
            return scores

        with patch('utils_MWVC.function.validate', side_effect=fake_validate) as mocked:
            best_w, _ = validate_restart({}, dataset, opts)

        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(best_w.tolist(), [3.0, 2.0])
        self.assertTrue(torch.equal(
            dataset['bast_ans'],
            torch.tensor([
                [False, True, False],
                [True, False, True],
            ]),
        ))

    def test_eval_seed_is_reproducible_and_restores_global_rngs(self):
        opts = SimpleNamespace(restart_num=4, sample_batch=2, eval_seed=123)

        def fake_validate(models, restarted, options, deterministic):
            count = restarted['graphs_matrix'].size(0)
            scores = torch.rand(count) + random.random() + float(np.random.rand())
            restarted['bast_ans'] = torch.zeros((count, 3), dtype=torch.bool)
            return scores

        random.seed(9)
        np.random.seed(9)
        expected_python = random.random()
        expected_numpy = float(np.random.rand())

        random.seed(9)
        np.random.seed(9)
        with patch('utils_MWVC.function.validate', side_effect=fake_validate):
            first, _ = validate_restart({}, make_dataset(), opts)
        actual_python = random.random()
        actual_numpy = float(np.random.rand())

        with patch('utils_MWVC.function.validate', side_effect=fake_validate):
            second, _ = validate_restart({}, make_dataset(), opts)

        self.assertTrue(torch.equal(first, second))
        self.assertEqual(actual_python, expected_python)
        self.assertEqual(actual_numpy, expected_numpy)


if __name__ == '__main__':
    unittest.main(verbosity=2)
