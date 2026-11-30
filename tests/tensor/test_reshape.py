"""Verify reshape preserves element order, graph links, and gradient mapping."""

import unittest

import numpy as np

from aurora.autograd import backward
from aurora.tensor import Tensor


class TensorReshapeTests(unittest.TestCase):
    def test_forward_preserves_element_order_and_parent_identity(self):
        cases = (
            (np.arange(6).reshape(2, 3), (3, 2)),
            (np.arange(8).reshape(2, 2, 2), (4, 2)),
            (7.0, (1, 1)),
            (np.empty((0, 3)), (3, 0)),
        )
        for values, target in cases:
            with self.subTest(original=np.shape(values), target=target):
                source = Tensor(values)

                result = source.reshape(target)

                self.assertIsInstance(result, Tensor)
                self.assertEqual(result.value.shape, target)
                np.testing.assert_array_equal(result.value.ravel(), np.ravel(values))
                self.assertEqual(len(result.parents), 1)
                self.assertIs(result.parents[0], source)
                np.testing.assert_array_equal(result.gradient, np.zeros(target))

    def test_forward_preserves_values_gradients_and_owned_storage(self):
        source = Tensor([[1, 2, 3], [4, 5, 6]], gradient=[[10, 20, 30], [40, 50, 60]])

        result = source.reshape((3, 2))

        np.testing.assert_array_equal(source.value, [[1, 2, 3], [4, 5, 6]])
        np.testing.assert_array_equal(source.gradient, [[10, 20, 30], [40, 50, 60]])
        self.assertFalse(np.shares_memory(source.value, result.value))
        self.assertFalse(np.shares_memory(source.gradient, result.gradient))

    def test_weighted_loss_restores_parent_gradient_layout_and_accumulates(self):
        source = Tensor([[1, 2, 3], [4, 5, 6]], gradient=[[10, 20, 30], [40, 50, 60]])
        result = source.reshape((3, 2))
        weights = Tensor([[1, -2], [3, 0], [0.5, 4]])

        backward((result * weights).sum())

        np.testing.assert_array_equal(result.gradient, [[1, -2], [3, 0], [0.5, 4]])
        self.assertEqual(source.gradient.shape, (2, 3))
        np.testing.assert_array_equal(source.gradient, [[11, 18, 33], [40, 50.5, 64]])
        np.testing.assert_array_equal(source.value, [[1, 2, 3], [4, 5, 6]])

    def test_backward_reaches_repeated_operand_before_reshape(self):
        source = Tensor([[1, 2], [3, 4], [5, 6]])
        result = (source + source).reshape((2, 3))
        weights = Tensor([[1, 2, 3], [4, 5, 6]])

        backward((result * weights).sum())

        np.testing.assert_array_equal(result.value, [[2, 4, 6], [8, 10, 12]])
        np.testing.assert_array_equal(source.gradient, [[2, 4], [6, 8], [10, 12]])

    def test_incompatible_element_count_raises_without_changing_parent(self):
        source = Tensor([1, 2, 3, 4, 5, 6], gradient=[10, 20, 30, 40, 50, 60])

        with self.assertRaises(ValueError):
            source.reshape((4, 2))

        np.testing.assert_array_equal(source.value, [1, 2, 3, 4, 5, 6])
        np.testing.assert_array_equal(source.gradient, [10, 20, 30, 40, 50, 60])


if __name__ == "__main__":
    unittest.main(verbosity=2)
