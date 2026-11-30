"""Verify default axis reversal and its gradient mapping."""

import unittest

import numpy as np

from aurora.autograd import backward
from aurora.tensor import Tensor


class TensorTransposeTests(unittest.TestCase):
    def test_matrix_rows_become_columns_with_a_connected_result(self):
        source = Tensor([[1, 2, 3], [4, 5, 6]], gradient=[[10, 20, 30], [40, 50, 60]])

        result = source.transpose()

        self.assertIsInstance(result, Tensor)
        np.testing.assert_array_equal(result.value, [[1, 4], [2, 5], [3, 6]])
        self.assertEqual(len(result.parents), 1)
        self.assertIs(result.parents[0], source)
        np.testing.assert_array_equal(source.value, [[1, 2, 3], [4, 5, 6]])
        np.testing.assert_array_equal(source.gradient, [[10, 20, 30], [40, 50, 60]])
        self.assertFalse(np.shares_memory(result.value, source.value))
        np.testing.assert_array_equal(result.gradient, np.zeros((3, 2)))

    def test_weighted_loss_maps_gradients_back_and_accumulates_once(self):
        source = Tensor([[1, 2, 3], [4, 5, 6]], gradient=[[10, 20, 30], [40, 50, 60]])
        result = source.transpose()
        weights = Tensor([[1, -2], [3, 0], [0.5, 4]])

        backward((result * weights).sum())

        np.testing.assert_array_equal(result.gradient, [[1, -2], [3, 0], [0.5, 4]])
        np.testing.assert_array_equal(source.gradient, [[11, 23, 30.5], [38, 50, 64]])
        self.assertEqual(source.gradient.shape, source.value.shape)
        self.assertEqual(result.gradient.shape, result.value.shape)

    def test_default_reverses_axes_and_two_transposes_restore_values(self):
        for values in (7.0, [1, 2, 3], np.arange(24).reshape(2, 3, 4)):
            with self.subTest(shape=np.shape(values)):
                source = Tensor(values)

                result = source.transpose()
                restored = result.transpose()

                self.assertEqual(result.value.shape, tuple(reversed(np.shape(values))))
                np.testing.assert_array_equal(result.value, np.transpose(values))
                np.testing.assert_array_equal(restored.value, values)

    def test_higher_rank_backward_reverses_axes_and_reaches_earlier_operations(self):
        source = Tensor(np.arange(24).reshape(2, 3, 4))
        result = (source + source).transpose()
        weights_values = np.arange(1, 25).reshape(4, 3, 2)

        backward((result * Tensor(weights_values)).sum())

        expected = np.empty((2, 3, 4))
        for i, j, k in np.ndindex(expected.shape):
            expected[i, j, k] = 2 * weights_values[k, j, i]
        np.testing.assert_array_equal(source.gradient, expected)
        np.testing.assert_array_equal(result.gradient, weights_values)


if __name__ == "__main__":
    unittest.main(verbosity=2)
