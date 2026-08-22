"""Focused verification for Task 5 ER/BA graph generators."""

import unittest

import torch

from options import get_opts
from utils_MWVC.function import generate_graphs
from utils_MWVC.weighting import W_HIGH, W_LOW


class RandomGraphGeneratorTests(unittest.TestCase):
    def assert_simple_undirected(self, adjacency):
        self.assertTrue(torch.equal(adjacency, adjacency.transpose(1, 2)))
        self.assertFalse(torch.diagonal(adjacency, dim1=1, dim2=2).any())

    def test_options_default_to_er_and_accept_ba(self):
        default = get_opts(['--no_cuda'])
        ba = get_opts(['--no_cuda', '--graph_type', 'ba', '--ba_m', '3'])

        self.assertEqual(default.graph_type, 'er')
        self.assertEqual(ba.graph_type, 'ba')
        self.assertEqual(ba.ba_m, 3)

    def test_er_extreme_probabilities(self):
        empty = generate_graphs(8, 0.0, 0.0, 2, graph_type='er')
        complete = generate_graphs(8, 1.0, 1.0, 2, graph_type='er')

        self.assert_simple_undirected(empty['graphs_matrix'])
        self.assert_simple_undirected(complete['graphs_matrix'])
        self.assertEqual(empty['e_size'].tolist(), [0.0, 0.0])
        self.assertEqual(complete['e_size'].tolist(), [28.0, 28.0])

    def test_ba_uses_preferential_attachment_without_duplicate_edges(self):
        torch.manual_seed(1234)
        n_size, m, count = 12, 2, 3
        dataset = generate_graphs(
            n_size, 0.0, 0.0, count, graph_type='ba', ba_m=m
        )
        adjacency = dataset['graphs_matrix']

        self.assert_simple_undirected(adjacency)
        expected_edges = m * (m + 1) // 2 + (n_size - m - 1) * m
        self.assertEqual(dataset['e_size'].tolist(), [float(expected_edges)] * count)
        for new_node in range(m + 1, n_size):
            older_neighbors = adjacency[:, new_node, :new_node].sum(dim=-1)
            self.assertTrue(torch.equal(
                older_neighbors,
                torch.full((count,), m, device=adjacency.device),
            ))

    def test_weights_are_inclusive_integer_range(self):
        torch.manual_seed(7)
        dataset = generate_graphs(50, 0.2, 0.2, 32, graph_type='er')
        weights = dataset['w']

        self.assertEqual((W_LOW, W_HIGH), (20, 121))
        self.assertGreaterEqual(weights.min().item(), 20)
        self.assertLessEqual(weights.max().item(), 120)
        self.assertTrue(torch.equal(weights, weights.round()))

    def test_invalid_ba_m_is_rejected(self):
        with self.assertRaises(ValueError):
            generate_graphs(5, 0.0, 0.0, 1, graph_type='ba', ba_m=5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
