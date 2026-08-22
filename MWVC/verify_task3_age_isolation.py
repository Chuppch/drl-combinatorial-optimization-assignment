import unittest

import torch

from train import clone_current_age


class AgeIsolationTests(unittest.TestCase):
    def test_current_age_has_independent_storage(self):
        history_snapshot = torch.tensor([[1, 2, 3], [4, 5, 6]])

        current_age = clone_current_age(history_snapshot)

        self.assertTrue(torch.equal(current_age, history_snapshot))
        self.assertNotEqual(current_age.data_ptr(), history_snapshot.data_ptr())

    def test_current_updates_do_not_pollute_history(self):
        history_snapshot = torch.tensor([[1, 2, 3]])
        expected_history = history_snapshot.clone()
        current_age = clone_current_age(history_snapshot)

        current_age.add_(10)

        self.assertTrue(torch.equal(history_snapshot, expected_history))
        self.assertTrue(torch.equal(current_age, expected_history + 10))


if __name__ == '__main__':
    unittest.main(verbosity=2)
