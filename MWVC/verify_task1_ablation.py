"""Focused verification for task 1 dynamic-feature ablation."""

import copy
import unittest
from types import SimpleNamespace

import torch

from DRL_model.Model_WVC import get_move_emd
from run import get_models


class Task1AblationTest(unittest.TestCase):
    def test_move_features_are_zeroed_without_changing_shape(self):
        dataset = {
            "graphs_matrix": torch.tensor(
                [[[0, 1, 0], [1, 0, 1], [0, 1, 0]]], dtype=torch.bool
            ),
            "w_norm": torch.tensor([[1.0, 2.0, 3.0]]),
        }
        age = torch.tensor([[0.0, 1.0, 2.0]])
        ans = torch.tensor([[True, False, True]])

        original = get_move_emd(dataset, age, ans, ablate_move_zeros=False)
        ablated = get_move_emd(dataset, age, ans, ablate_move_zeros=True)

        self.assertEqual(original.shape, (1, 3, 3))
        self.assertEqual(ablated.shape, original.shape)
        self.assertGreater(torch.count_nonzero(original).item(), 0)
        self.assertEqual(torch.count_nonzero(ablated).item(), 0)

    def test_flag_reaches_current_and_old_actor_critic_models(self):
        opts = SimpleNamespace(
            input_dim=4,
            embedding_dim=16,
            n_heads=4,
            n_encoder_layers=1,
            normalization="instance",
            move_dim=3,
            n_decode_layers=1,
            ablate_move_zeros=1,
            device=torch.device("cpu"),
        )

        models = get_models(opts, {})
        models_old = copy.deepcopy(models)
        model_names = ("add_actor", "delete_actor", "critic")

        self.assertTrue(all(models[name].ablate_move_zeros for name in model_names))
        self.assertTrue(all(models_old[name].ablate_move_zeros for name in model_names))


if __name__ == "__main__":
    unittest.main(verbosity=2)
